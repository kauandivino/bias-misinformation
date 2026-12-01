"""Verificação pós-extração dos embeddings (adendo A1; NÃO usa rótulos).

Para cada nível confere a integridade (rids únicos e iguais aos textos do nível, formas, valores
finitos) e o ALINHAMENTO rid → linha: recodifica, um por vez (lote de 1, sem padding), uma amostra
aleatória de itens mais os mais longos e compara com a linha armazenada para aquele rid. Uma linha
trocada daria diferença relativa da ordem de 1; o ruído de lote/padding em float32 fica perto de 1e-6.
Fica fora de ``embed.py`` para não alterar as dependências do estágio de extração já registrado.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.encoders.embed import embeddings_dir, encode_batch, level_texts, load_encoder, results_root
from provbias.paths import Paths
from provbias.utils.io import write_json
from provbias.utils.seeds import derive_seed

REL_TOL = 1e-4


def verify_level(tok, model, texts: pd.Series, out_dir: Path, level: str, max_length: int,
                 rng: np.random.Generator, n_sample: int = 25, n_longest: int = 5) -> dict[str, Any]:
    x = np.load(out_dir / f"{level}.npy", mmap_mode="r")
    idx = pd.read_parquet(out_dir / f"{level}_index.parquet")
    lp = out_dir / f"{level}_layers.npy"
    xl = np.load(lp, mmap_mode="r") if lp.exists() else None
    d = int(model.config.hidden_size)
    checks = {
        "rids_unique": bool(idx["rid"].is_unique),
        "rids_match_level_texts": set(idx["rid"]) == set(texts.index),
        "shape_ok": x.shape == (len(idx), d)
        and (xl is None or xl.shape == (len(idx), model.config.num_hidden_layers + 1, d)),
        "finite": bool(np.isfinite(np.asarray(x)).all())
        and (xl is None or bool(np.isfinite(np.asarray(xl, dtype=np.float32)).all())),
    }
    row = pd.Series(np.arange(len(idx)), index=idx["rid"].to_numpy())
    longest = idx.sort_values("n_tokens", ascending=False, kind="stable")["rid"].head(n_longest).tolist()
    pool = idx["rid"].to_numpy()
    sample = [*rng.choice(pool, size=min(n_sample, len(pool)), replace=False).tolist(), *longest]
    max_abs, max_rel, max_layers = 0.0, 0.0, 0.0
    for rid in sample:
        last, layers = encode_batch(tok, model, [texts.loc[rid]], max_length, xl is not None)
        stored = np.asarray(x[row[rid]], dtype=np.float32)
        max_abs = max(max_abs, float(np.abs(last[0] - stored).max()))
        max_rel = max(max_rel, float(np.linalg.norm(last[0] - stored) / max(np.linalg.norm(stored), 1e-12)))
        if xl is not None:  # comparação na precisão de armazenamento (float16)
            max_layers = max(max_layers, float(np.abs(layers[0].astype(np.float16).astype(np.float32)
                                                      - np.asarray(xl[row[rid]], dtype=np.float32)).max()))
    ok = all(checks.values()) and max_rel < REL_TOL
    return {"level": level, "n": len(idx), **checks, "n_checked": len(sample),
            "max_abs_diff_last": max_abs, "max_rel_diff_last": max_rel,
            "max_abs_diff_layers_f16": max_layers if xl is not None else None,
            "share_truncated": float(idx["truncated"].mean()), "ok": ok}


def run_verify(paths: Paths, params: dict[str, Any], rep: str, n_sample: int = 25, n_longest: int = 5
               ) -> tuple[list[Path], dict[str, Any]]:
    cfg = params["encoders"][rep]
    tok, model = load_encoder(cfg, paths.root / "models" / "hf_cache")
    out_dir = embeddings_dir(paths, rep)
    rows = []
    for level in cfg["levels"]:
        rng = np.random.default_rng(derive_seed(int(params["seed"]), "a1", "embed-verify", rep, level))
        rows.append(verify_level(tok, model, level_texts(paths, params, level), out_dir, level,
                                 int(cfg["max_length"]), rng, n_sample, n_longest))
    ok = all(r["ok"] for r in rows)
    report = {"representation": rep, "rel_tol": REL_TOL, "ok": ok, "levels": rows}
    path = write_json(report, results_root(paths, rep) / "embed_verify" / "embed_verify.json")
    if not ok:
        raise RuntimeError(f"verificação dos embeddings falhou: {[r['level'] for r in rows if not r['ok']]}")
    return [path], {"ok": ok, "max_rel_diff_last": max(r["max_rel_diff_last"] for r in rows)}
