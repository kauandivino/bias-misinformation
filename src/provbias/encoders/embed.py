"""Extração de embeddings congelados de um encoder pré-treinado (adendo A1).

Cada texto vira a MÉDIA dos estados ocultos sobre as posições não-pad (inclui [CLS] e [SEP], como no
sentence-transformers), com truncamento em ``max_length`` tokens (mantém o início do texto).

Os textos são exatamente os do E1: ``apply_level`` sobre o corpus auditado, com a MESMA semente por
nível (``derive_seed(master, "e1", nível)``). Assim, a janela aleatória de L5/L6 é a mesma vista pelo
TF-IDF, e a comparação entre representações é pareada item a item.

Reprodutibilidade:
- modelo fixado por ``revision`` (commit do Hugging Face Hub);
- ordem de processamento determinística (comprimento decrescente, desempate estável pela ordem do
  corpus), lotes por orçamento de tokens, número de threads fixo, ``model.eval()`` e
  ``torch.inference_mode()`` (sem dropout, sem aleatoriedade);
- pontos de retomada por bloco (``_parts/``): uma execução interrompida continua de onde parou e
  produz os mesmos bytes (os blocos já gravados são reutilizados como estão);
- hashes SHA-256 de todas as saídas em ``meta.json`` e no manifesto da execução.

Nenhum rótulo é lido aqui.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.experiments.common import load_inputs
from provbias.experiments.ladder import apply_level
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.io import read_json, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


# ----------------------------------------------------------------------------------- caminhos
def embeddings_dir(paths: Paths, rep: str) -> Path:
    return paths.processed / "embeddings" / rep


def results_root(paths: Paths, rep: str) -> Path:
    """``results/encoders/<rep>`` — não se sobrepõe às saídas DVC de e1/e2."""
    return paths.results / "encoders" / rep


# ------------------------------------------------------------------------------------ textos
def level_texts(paths: Paths, params: dict[str, Any], level: str) -> pd.Series:
    """Textos do nível ``level``, idênticos aos do E1 (mesma ordem, mesma semente); sem os NaN de L5/L6."""
    corpus, _ = load_inputs(paths)
    master = int(params["seed"])
    w = int(params.get("e1", {}).get("window_tokens", 12))
    t = apply_level(corpus["text"], level, w=w, seed=derive_seed(master, "e1", level))
    return t[t.notna()]


# ---------------------------------------------------------------------------------- modelo
def load_encoder(cfg: dict[str, Any], cache_dir: Path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(int(cfg.get("num_threads", 4)))
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"], cache_dir=str(cache_dir))
    # use_safetensors=False: carrega o arquivo de pesos DA REVISÃO FIXADA. Sem isso, o transformers 5
    # pode buscar um safetensors num ramo de conversão automática (refs/pr/N), fora da revisão fixada
    # (verificado em 2026-12-01: pesos idênticos, diferença máxima 0,0; ver preregistro_A1 §2).
    model = AutoModel.from_pretrained(cfg["hf_id"], revision=cfg["revision"], cache_dir=str(cache_dir),
                                      use_safetensors=bool(cfg.get("use_safetensors", False)))
    model.eval()
    return tok, model


def weights_sha256(cfg: dict[str, Any], cache_dir: Path) -> str:
    """SHA-256 do arquivo de pesos efetivamente usado (registrado em meta.json)."""
    from huggingface_hub import hf_hub_download

    fname = "model.safetensors" if cfg.get("use_safetensors", False) else "pytorch_model.bin"
    return sha256_file(Path(hf_hub_download(cfg["hf_id"], fname, revision=cfg["revision"],
                                            cache_dir=str(cache_dir))))


def token_lengths(tok, texts: list[str], max_length: int) -> np.ndarray:
    """Comprimento em tokens (com especiais) SEM truncar; o truncamento é aplicado depois."""
    ids = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    return np.fromiter((len(x) for x in ids), dtype=np.int64, count=len(ids))


def plan_batches(lengths: np.ndarray, max_length: int, batch_tokens: int) -> list[np.ndarray]:
    """Lotes em ordem de comprimento decrescente; cada lote respeita ``n * maior_comprimento <= batch_tokens``."""
    eff = np.minimum(lengths, max_length)
    order = np.argsort(-eff, kind="stable")
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = int(eff[i])
        new_max = max(cur_max, L)
        if cur and new_max * (len(cur) + 1) > batch_tokens:
            batches.append(np.array(cur, dtype=np.int64))
            cur, new_max = [], L
        cur.append(int(i))
        cur_max = new_max
    if cur:
        batches.append(np.array(cur, dtype=np.int64))
    return batches


def plan_chunks(batches: list[np.ndarray], lengths: np.ndarray, max_length: int, chunk_tokens: int
                ) -> list[list[np.ndarray]]:
    """Agrupa lotes consecutivos em blocos de ~``chunk_tokens`` (unidade de retomada)."""
    eff = np.minimum(lengths, max_length)
    chunks, cur, acc = [], [], 0
    for b in batches:
        cur.append(b)
        acc += int(eff[b].max()) * len(b)
        if acc >= chunk_tokens:
            chunks.append(cur)
            cur, acc = [], 0
    if cur:
        chunks.append(cur)
    return chunks


def encode_batch(tok, model, texts: list[str], max_length: int, store_layers: bool
                 ) -> tuple[np.ndarray, np.ndarray | None]:
    """Média sobre posições não-pad: última camada (float32) e, opcionalmente, todas as camadas."""
    import torch

    enc = tok(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    with torch.inference_mode():
        out = model(**enc, output_hidden_states=store_layers)
    m = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
    denom = m.sum(dim=1)
    last = (out.last_hidden_state.to(torch.float32) * m).sum(dim=1) / denom
    layers = None
    if store_layers:
        hs = torch.stack(out.hidden_states, dim=1).to(torch.float32)          # (b, L+1, T, d)
        layers = ((hs * m.unsqueeze(1)).sum(dim=2) / denom.unsqueeze(1)).numpy()
    return last.numpy().astype(np.float32), layers


@dataclass
class LevelResult:
    level: str
    n: int
    seconds: float
    files: list[Path]


def embed_level(tok, model, texts: pd.Series, out_dir: Path, level: str, cfg: dict[str, Any],
                parts_root: Path | None = None, cleanup: bool = True) -> LevelResult:
    """Extrai um nível. Blocos de retomada ficam em ``parts_root/<nível>`` (fora das saídas do DVC) e
    são apagados ao fim, depois da montagem verificada (``cleanup``)."""
    max_length = int(cfg["max_length"])
    store_layers = bool(cfg.get("store_layers", False))
    t0 = time.time()
    rids = texts.index.to_numpy()
    tl = texts.tolist()
    lengths = token_lengths(tok, tl, max_length)
    batches = plan_batches(lengths, max_length, int(cfg["batch_tokens"]))
    chunks = plan_chunks(batches, lengths, max_length, int(cfg["chunk_tokens"]))
    parts = (parts_root or out_dir / "_parts") / level
    parts.mkdir(parents=True, exist_ok=True)
    total_tok = int(np.minimum(lengths, max_length).sum())
    log.info("%s: %d textos, %d tokens (trunc. %d), %d lotes, %d blocos", level, len(tl), total_tok,
             max_length, len(batches), len(chunks))
    done_tok = 0
    for ci, chunk in enumerate(chunks):
        part = parts / f"{ci:05d}.npz"
        idx = np.concatenate(chunk)
        ctok = int(np.minimum(lengths[idx], max_length).sum())
        if part.exists():
            with np.load(part) as z:
                if np.array_equal(z["idx"], idx):
                    done_tok += ctok
                    continue
            log.warning("%s: bloco %s inconsistente com o plano atual — recalculado", level, part.name)
        tc = time.time()
        lasts, layers = [], []
        for b in chunk:
            last, lay = encode_batch(tok, model, [tl[i] for i in b], max_length, store_layers)
            lasts.append(last)
            if lay is not None:
                layers.append(lay.astype(np.float16))
        payload = {"idx": idx, "last": np.concatenate(lasts)}
        if layers:
            payload["layers"] = np.concatenate(layers)
        tmp = part.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        tmp.replace(part)  # escrita atômica: um bloco parcial nunca é confundido com um completo
        done_tok += ctok
        rate = ctok / max(time.time() - tc, 1e-9)
        log.info("%s: bloco %d/%d (%.0f tokens/s; restam ~%.0f min)", level, ci + 1, len(chunks), rate,
                 (total_tok - done_tok) / max(rate, 1e-9) / 60)
    # ---- montagem na ordem do corpus
    d = int(model.config.hidden_size)
    last_all = np.full((len(tl), d), np.nan, dtype=np.float32)
    layers_all = (np.full((len(tl), model.config.num_hidden_layers + 1, d), np.nan, dtype=np.float16)
                  if store_layers else None)
    for ci in range(len(chunks)):
        with np.load(parts / f"{ci:05d}.npz") as z:
            last_all[z["idx"]] = z["last"]
            if layers_all is not None:
                layers_all[z["idx"]] = z["layers"]
    if np.isnan(last_all).any():
        raise RuntimeError(f"{level}: há itens sem embedding após a montagem")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [out_dir / f"{level}.npy"]
    np.save(files[0], last_all)
    if layers_all is not None:
        files.append(out_dir / f"{level}_layers.npy")
        np.save(files[-1], layers_all)
    index = pd.DataFrame({"rid": rids, "n_tokens": lengths, "truncated": lengths > max_length})
    files.append(write_parquet(index, out_dir / f"{level}_index.parquet"))
    if cleanup:
        shutil.rmtree(parts, ignore_errors=True)
    return LevelResult(level, len(tl), time.time() - t0, files)


# ------------------------------------------------------------------------------------ estágio
def run_embed(paths: Paths, params: dict[str, Any], rep: str, levels: list[str] | None = None
              ) -> tuple[list[Path], dict[str, Any]]:
    from importlib import metadata

    cfg = params["encoders"][rep]
    levels = levels or list(cfg["levels"])
    out_dir = embeddings_dir(paths, rep)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.root / "models" / "hf_cache"
    tok, model = load_encoder(cfg, cache_dir)
    corpus, _ = load_inputs(paths)
    meta_path = out_dir / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {"levels": {}}
    written, summary, timings = [], [], {}
    for level in levels:
        texts = level_texts(paths, params, level)
        res = embed_level(tok, model, texts, out_dir, level, cfg, parts_root=paths.interim / "embed_parts" / rep)
        idx = pd.read_parquet(out_dir / f"{level}_index.parquet")
        src = corpus.loc[idx["rid"], "source"].to_numpy()
        for s in sorted(set(src)):
            m = src == s
            summary.append({"level": level, "source": s, "n": int(m.sum()),
                            "median_tokens": float(np.median(idx["n_tokens"].to_numpy()[m])),
                            "share_truncated": float(idx["truncated"].to_numpy()[m].mean())})
        meta["levels"][level] = {"n": res.n, "sha256": {f.name: sha256_file(f) for f in res.files}}
        timings[level] = round(res.seconds / 60, 1)
        written += res.files
        log.info("%s concluído em %.1f min", level, res.seconds / 60)
    meta.update({
        "representation": rep, "hf_id": cfg["hf_id"], "revision": cfg["revision"],
        "weights_sha256": weights_sha256(cfg, cache_dir),
        "max_length": int(cfg["max_length"]), "pooling": cfg["pooling"],
        "hidden_size": int(model.config.hidden_size), "num_layers": int(model.config.num_hidden_layers),
        "versions": {p: metadata.version(p) for p in ("torch", "transformers", "tokenizers")},
        "num_threads": int(cfg.get("num_threads", 4)),
    })
    written.append(write_json(meta, meta_path))
    res_dir = results_root(paths, rep) / "embed"
    written += write_table(pd.DataFrame(summary), res_dir / "embed_coverage")
    return written, {"levels": {k: v["n"] for k, v in meta["levels"].items()}, "minutes": timings,
                     "versions": meta["versions"]}


# ------------------------------------------------------------------------------------ leitura
class EmbeddingStore:
    """Acesso às matrizes por nível; linhas indexadas por ``rid``."""

    def __init__(self, paths: Paths, rep: str) -> None:
        self.dir = embeddings_dir(paths, rep)
        self._cache: dict[str, tuple[np.ndarray, pd.Series]] = {}

    def level(self, level: str) -> tuple[np.ndarray, pd.Series]:
        if level not in self._cache:
            x = np.load(self.dir / f"{level}.npy")
            idx = pd.read_parquet(self.dir / f"{level}_index.parquet")
            row = pd.Series(np.arange(len(idx)), index=idx["rid"].to_numpy())
            self._cache[level] = (x, row)
        return self._cache[level]

    def rows(self, level: str, rids) -> np.ndarray:
        x, row = self.level(level)
        return x[row.loc[np.asarray(rids)].to_numpy()]

    def available(self, level: str) -> pd.Index:
        return self.level(level)[1].index
