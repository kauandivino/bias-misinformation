"""Ajuste fino do BERTimbau-base na matriz reduzida do adendo A3 (roda em GPU: Kaggle/Colab).

Modelo: encoder pré-treinado + dropout + camada linear sobre a MÉDIA da última camada (posições
não-pad, como no A1). Assim o detector ajustado lê a mesma representação que o detector linear do
A1 lia, agora ajustada, e as análises do A2 (sondas, LEACE) se aplicam a ela sem mudança de forma.

Procedimento por tarefa (``common.Job``), fixado no pré-registro A3:
- textos L0 idênticos aos do A1 (``level_texts``), truncados em ``max_length`` tokens;
- perda de entropia cruzada com pesos de classe balanceados (como ``class_weight=balanced``);
- AdamW, aquecimento linear e decaimento linear, ``epochs`` épocas, recorte de gradiente;
- lotes de tamanho fixo com ordem por comprimento dentro de megalotes aleatórios (menos padding);
- seleção da ÉPOCA pelo macro-F1 na validação ID do fold (nunca no teste ou no OOD);
- B4: rótulos de treino e validação permutados dentro da fonte com a MESMA sequência do B4 do A1;
- regra de instabilidade pré-registrada: se o modelo prevê uma só classe na validação em todas as
  épocas, refaz com a semente de reinício seguinte (no máximo ``max_restarts`` vezes);
- determinismo: sementes derivadas por nome e algoritmos determinísticos do PyTorch quando houver
  (em GPU, a reprodução bit a bit não é garantida; versões e dispositivo vão para o registro).

Saídas por tarefa em ``<out>/jobs/<id>/``: ``preds.parquet`` (P(falsa) no teste), opcionalmente
``layers.npy`` (médias das 13 camadas, float16) e/ou ``last.npy`` (última camada, float32) para TODOS
os itens, ``rids.parquet`` (ordem das linhas) e, por último, ``job.json`` (marca de conclusão, com
curva de validação, tempos, versões e SHA-256 de cada arquivo). Tarefas concluídas são puladas, o
que torna a execução retomável entre sessões.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a3.common import Job, jobs, require_frozen_a3
from provbias.eval.permutation import permute_within
from provbias.experiments.common import iter_folds, load_inputs
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


# ----------------------------------------------------------------------------------- modelo
def build_detector(encoder, dropout: float):
    import torch
    from torch import nn

    class Detector(nn.Module):
        def __init__(self, enc) -> None:
            super().__init__()
            self.encoder = enc
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(enc.config.hidden_size, 2)

        def forward(self, input_ids, attention_mask, hidden: bool = False):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=hidden)
            m = attention_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
            pooled = (out.last_hidden_state * m).sum(1) / m.sum(1)
            logits = self.head(self.dropout(pooled))
            if not hidden:
                return logits, pooled
            hs = torch.stack(out.hidden_states, dim=1)                     # (b, L+1, T, d)
            layers = (hs * m.unsqueeze(1)).sum(2) / m.sum(1).unsqueeze(1)  # (b, L+1, d)
            return logits, pooled, layers

    return Detector(encoder)


# ----------------------------------------------------------------------------------- lotes
def train_batches(lengths: np.ndarray, batch_size: int, megabatch: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Ordem aleatória; dentro de cada megalote (``megabatch`` lotes), ordena por comprimento e corta em
    lotes; a ordem dos lotes é embaralhada de novo. Cada item aparece exatamente uma vez por época."""
    order = rng.permutation(len(lengths))
    size = batch_size * megabatch
    out = []
    for s in range(0, len(order), size):
        chunk = order[s:s + size]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        out += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


def eval_batches(lengths: np.ndarray, token_budget: int) -> list[np.ndarray]:
    """Lotes determinísticos para inferência (comprimento decrescente, orçamento de tokens)."""
    order = np.argsort(-lengths, kind="stable")
    out, cur, cur_max = [], [], 0
    for i in order:
        L = int(lengths[i])
        if cur and max(cur_max, L) * (len(cur) + 1) > token_budget:
            out.append(np.array(cur))
            cur, cur_max = [], 0
        cur.append(int(i))
        cur_max = max(cur_max, L)
    if cur:
        out.append(np.array(cur))
    return out


def collate(ids: list[list[int]], idx: np.ndarray, pad_id: int, device):
    import torch

    seqs = [ids[i] for i in idx]
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    m = torch.zeros((len(seqs), T), dtype=torch.long)
    for k, s in enumerate(seqs):
        x[k, :len(s)] = torch.tensor(s, dtype=torch.long)
        m[k, :len(s)] = 1
    return x.to(device), m.to(device)


def macro_f1_binary(y: np.ndarray, p_fake: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, (p_fake >= 0.5).astype(int), average="macro", labels=[0, 1], zero_division=0))


# ----------------------------------------------------------------------------------- uma tarefa
def predict(model, ids, idx: np.ndarray, pad_id: int, device, cfg: dict, hidden: bool = False):
    """P(falsa) para ``idx`` e, se ``hidden``, médias por camada (float16) e última camada (float32)."""
    import torch

    lengths = np.array([len(ids[i]) for i in idx])
    probs = np.empty(len(idx), dtype=np.float64)
    last = np.empty((len(idx), model.head.in_features), dtype=np.float32)
    layers = None
    model.eval()
    with torch.inference_mode():
        for b in eval_batches(lengths, int(cfg["eval_token_budget"])):
            x, m = collate(ids, idx[b], pad_id, device)
            with _autocast(device, cfg):
                out = model(x, m, hidden=hidden)
            probs[b] = torch.softmax(out[0].float(), dim=-1)[:, 1].cpu().numpy()
            last[b] = out[1].float().cpu().numpy()
            if hidden:
                if layers is None:
                    layers = np.empty((len(idx), out[2].shape[1], out[2].shape[2]), dtype=np.float16)
                layers[b] = out[2].float().cpu().numpy().astype(np.float16)
    return probs, last, layers


def _autocast(device, cfg):
    import contextlib

    import torch

    if str(device).startswith("cuda") and cfg.get("fp16", True):
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def train_one(job: Job, data: dict, cfg: dict, master: int, make_encoder, device, attempt: int = 0) -> dict:
    """Ajusta uma tarefa e devolve o modelo da melhor época (validação) e o registro de treino."""
    import torch

    seed = derive_seed(master, "a3", job.protocol, job.fold, job.model, job.replicate, attempt)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = data["tr"], data["va"]
    y_tr, y_va = data["y_tr"], data["y_va"]
    model = build_detector(make_encoder(), float(cfg["dropout"])).to(device)
    ids, pad = data["ids"], data["pad_id"]
    counts = np.bincount(y_tr, minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError(f"{job.id}: treino sem uma das classes")
    weights = torch.tensor(len(y_tr) / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": float(cfg["weight_decay"])},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=float(cfg["lr"]))
    lengths = np.array([len(ids[i]) for i in tr])
    n_steps = int(cfg["epochs"]) * int(np.ceil(len(tr) / int(cfg["batch_size"])))
    warm = int(round(float(cfg["warmup_ratio"]) * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (n_steps - s) / max(1, n_steps - warm)))
    use_scaler = str(device).startswith("cuda") and cfg.get("fp16", True)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    curve, best = [], (-np.inf, None, None)
    t0 = time.time()
    step = 0
    for epoch in range(int(cfg["epochs"])):
        model.train()
        tot, nb = 0.0, 0
        for b in train_batches(lengths, int(cfg["batch_size"]), int(cfg["megabatch"]), rng):
            x, m = collate(ids, tr[b], pad, device)
            yb = torch.tensor(y_tr[b], dtype=torch.long, device=device)
            with _autocast(device, cfg):
                logits, _ = model(x, m)
                loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
                opt.step()
            sched.step()
            step += 1
            tot += float(loss.detach())
            nb += 1
        p_va, _, _ = predict(model, ids, va, pad, device, cfg)
        f1 = macro_f1_binary(y_va, p_va)
        single = bool(((p_va >= 0.5).all()) or ((p_va < 0.5).all()))
        curve.append({"epoch": epoch + 1, "train_loss": tot / max(nb, 1), "val_macro_f1": f1,
                      "val_single_class": single, "seconds": time.time() - t0})
        log.info("A3 %s época %d: perda %.4f, val macro-F1 %.4f", job.id, epoch + 1, tot / max(nb, 1), f1)
        if f1 > best[0]:
            best = (f1, epoch + 1, {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return {"model": model, "seed": seed, "attempt": attempt, "best_epoch": best[1], "best_val_macro_f1": best[0],
            "curve": curve, "degenerate": all(c["val_single_class"] for c in curve), "steps": step,
            "train_seconds": time.time() - t0}


# ----------------------------------------------------------------------------------- dados
def fold_data(job: Job, corpus: pd.DataFrame, splits: pd.DataFrame, pos: pd.Series, master: int) -> dict:
    """Índices (linhas da tabela de textos) e rótulos de treino/validação/teste da tarefa."""
    tr, va, te = next((t, v, s) for f, t, v, s in iter_folds(corpus, splits, job.protocol) if str(f) == job.fold)
    y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()
    if job.model == "B4":  # mesma sequência do B4 do A1: semente do fold do E2 principal
        rng = np.random.default_rng(derive_seed(master, "e2", "main", job.protocol, job.fold))
        y_tr = permute_within(y_tr, tr["source"].to_numpy(), rng)
        y_va = permute_within(y_va, va["source"].to_numpy(), rng)
    elif job.model != "F1":
        raise ValueError(job.model)
    return {"tr": pos.loc[tr.index].to_numpy(), "va": pos.loc[va.index].to_numpy(), "te": pos.loc[te.index].to_numpy(),
            "y_tr": (y_tr == "fake").astype(int), "y_va": (y_va == "fake").astype(int),
            "te_rid": te["rid"].to_numpy()}


def _atomic_save(fn, path: Path) -> None:
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    fn(tmp)
    tmp.replace(path)


def run_job(job: Job, base: dict, cfg: dict, master: int, make_encoder, device, out_dir: Path) -> dict:
    d = out_dir / "jobs" / job.id
    d.mkdir(parents=True, exist_ok=True)
    data = {**base, **fold_data(job, base["corpus"], base["splits"], base["pos"], master)}
    attempts = []
    for attempt in range(int(cfg["max_restarts"]) + 1):
        res = train_one(job, data, cfg, master, make_encoder, device, attempt)
        attempts.append({k: res[k] for k in ("seed", "attempt", "best_epoch", "best_val_macro_f1", "degenerate", "curve")})
        if not res["degenerate"]:
            break
        if attempt < int(cfg["max_restarts"]):
            log.warning("A3 %s: degenerado (uma classe na validação em todas as épocas) — reinício %d", job.id, attempt + 1)
        else:
            log.warning("A3 %s: degenerado após %d reinícios — registrado como degenerado", job.id, attempt)
    model, files = res["model"], {}
    t1 = time.time()
    p_te, _, _ = predict(model, data["ids"], data["te"], data["pad_id"], device, cfg)
    pr = pd.DataFrame({"protocol": job.protocol, "fold": job.fold, "rid": data["te_rid"], "score": p_te})
    _atomic_save(lambda p: pr.to_parquet(p, index=False), d / "preds.parquet")
    files["preds.parquet"] = d / "preds.parquet"
    if job.store in ("layers", "last"):
        allidx = np.arange(len(data["ids"]))
        _, last, layers = predict(model, data["ids"], allidx, data["pad_id"], device, cfg, hidden=job.store == "layers")
        _atomic_save(lambda p: np.save(p, last), d / "last.npy")
        files["last.npy"] = d / "last.npy"
        if layers is not None:
            _atomic_save(lambda p: np.save(p, layers), d / "layers.npy")
            files["layers.npy"] = d / "layers.npy"
        _atomic_save(lambda p: pd.DataFrame({"rid": base["rids"]}).to_parquet(p, index=False), d / "rids.parquet")
        files["rids.parquet"] = d / "rids.parquet"
    rec = {"job": job.__dict__ | {"id": job.id}, "attempts": attempts, "final_attempt": res["attempt"],
           "seed": res["seed"], "best_epoch": res["best_epoch"], "best_val_macro_f1": res["best_val_macro_f1"],
           "degenerate": res["degenerate"], "steps": res["steps"], "train_seconds": res["train_seconds"],
           "infer_seconds": time.time() - t1, "n_train": len(data["tr"]), "n_val": len(data["va"]),
           "n_test": len(data["te"]), "env": base["env"], "config": cfg,
           "sha256": {k: sha256_file(v) for k, v in files.items()}}
    _atomic_save(lambda p: p.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8"),
                 d / "job.json")
    del model
    return rec


# ----------------------------------------------------------------------------------- execução
def environment(device) -> dict:
    from importlib import metadata

    import torch

    env = {"device": str(device), "torch": torch.__version__,
           "versions": {p: _version(metadata, p) for p in ("transformers", "tokenizers", "numpy", "scikit-learn")},
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    if str(device).startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def _version(metadata, p):
    try:
        return metadata.version(p)
    except metadata.PackageNotFoundError:
        return None


def prepare(paths: Paths, params: dict[str, Any], tokenizer) -> dict:
    from provbias.encoders.embed import level_texts

    cfg = params["a3"]["finetune"]
    corpus, splits = load_inputs(paths)
    texts = level_texts(paths, params, "L0")
    if len(texts) != len(corpus) or not (texts.index == corpus.index).all():
        raise RuntimeError("textos L0 não cobrem o corpus na mesma ordem")
    ids = tokenizer(texts.tolist(), truncation=True, max_length=int(cfg["max_length"]))["input_ids"]
    pos = pd.Series(np.arange(len(texts)), index=texts.index)
    return {"corpus": corpus, "splits": splits, "ids": ids, "pad_id": tokenizer.pad_token_id, "pos": pos,
            "rids": texts.index.to_numpy()}


def run_finetune(paths: Paths, params: dict[str, Any], out_dir: Path, max_hours: float = 11.0,
                 only: list[str] | None = None, exploratory: bool = False, make_encoder=None, tokenizer=None,
                 device=None) -> tuple[list, dict]:
    import torch

    require_frozen_a3(paths, "a3-finetune", allow_exploratory=exploratory)
    master = int(params["seed"])
    cfg = params["a3"]["finetune"]
    enc_cfg = params["encoders"][params["a3"]["base"]]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    if make_encoder is None:  # modelo real: revisão fixada, pesos conferidos contra o congelado
        from transformers import AutoModel, AutoTokenizer

        from provbias.a3.common import frozen_weights_sha256
        from provbias.encoders.embed import weights_sha256

        cache = paths.root / "models" / "hf_cache"
        tokenizer = AutoTokenizer.from_pretrained(enc_cfg["hf_id"], revision=enc_cfg["revision"], cache_dir=str(cache))
        w = weights_sha256(enc_cfg, cache)
        want = frozen_weights_sha256(paths)
        if not exploratory and want and w != want:
            raise RuntimeError(f"pesos ({w[:12]}…) diferem dos congelados ({want[:12]}…)")

        def make_encoder():
            return AutoModel.from_pretrained(enc_cfg["hf_id"], revision=enc_cfg["revision"], cache_dir=str(cache),
                                             use_safetensors=bool(enc_cfg.get("use_safetensors", False)))
    base = prepare(paths, params, tokenizer)
    base["env"] = environment(device)
    folds = {p: sorted(base["splits"].loc[base["splits"]["protocol"] == p, "fold"].astype(str).unique())
             for p in {j["protocol"] for j in params["a3"]["matrix"]["jobs"]} | {params["a3"]["matrix"]["seed_replicates"]["protocol"]}}
    todo = [j for j in jobs(params, folds) if only is None or j.id in only]
    t0, done, skipped, durations = time.time(), [], [], []
    for j in todo:
        if (out_dir / "jobs" / j.id / "job.json").exists():
            skipped.append(j.id)
            continue
        est = float(np.median(durations)) if durations else 0.0
        if (time.time() - t0 + est) / 3600 > max_hours:
            log.warning("A3: orçamento de %.1f h esgotado; pare aqui e retome em outra sessão", max_hours)
            break
        ts = time.time()
        run_job(j, base, cfg, master, make_encoder, device, out_dir)
        durations.append(time.time() - ts)
        done.append(j.id)
        log.info("A3 %s concluída em %.1f min (%d/%d)", j.id, durations[-1] / 60, len(done) + len(skipped), len(todo))
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    remaining = [j.id for j in todo if not (out_dir / "jobs" / j.id / "job.json").exists()]
    return [], {"done": done, "skipped": skipped, "remaining": remaining, "env": base["env"]}
