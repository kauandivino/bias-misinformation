"""Parte G do A9 (GPU: Colab ou Kaggle): detectores ajustados em todas as fontes antigas, aplicados às novas.

O treino é o do A5 (``a5.train.train_one``), chamado pela tarefa do A8 (``a8.gpu.run_job``), sem mudança. Muda a
divisão (protocolo NEW) e, por isso, a semente derivada. As tarefas ``emb`` guardam só as fontes novas.
"""

from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a3.finetune import environment, prepare
from provbias.a5.common import claim
from provbias.a8.gpu import _retry, load_real, run_job
from provbias.a9.common import a9_paths, jobs, require_frozen_a9
from provbias.paths import Paths
from provbias.utils.logging import get_logger

log = get_logger(__name__)


def subsample(splits: pd.DataFrame, corpus: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Teste do ambiente: ~``limit`` itens por parte, com todas as fontes de cada parte."""
    s = splits.assign(source=corpus["source"].reindex(splits["rid"]).to_numpy())
    n = s.groupby("part")["source"].transform("nunique")
    order = s.sample(frac=1, random_state=0).groupby(["part", "source"]).cumcount()
    return s[order.reindex(s.index) < np.ceil(limit / n)].drop(columns="source")


def load_base(paths: Paths, params: dict[str, Any], tok, env: dict, limit: int | None) -> dict[str, Any]:
    base = {**prepare(a9_paths(paths), params, tok), "env": env}
    if limit:
        base["splits"] = subsample(base["splits"], base["corpus"], limit)
    return base


def only_new(base: dict[str, Any]) -> dict[str, Any]:
    te = base["splits"].loc[base["splits"]["part"] == "test", "rid"]
    pos = np.sort(base["pos"].loc[te].to_numpy())
    return {**base, "ids": [base["ids"][i] for i in pos], "rids": base["rids"][pos]}


def run_gpu(paths: Paths, params: dict[str, Any], out_dir: Path, max_hours: float = 11.0, only: list[str] | None = None,
            exploratory: bool = False, worker: str = "w0", device=None, loader=None, limit: int | None = None) -> dict[str, Any]:
    """Retomável: tarefa com ``job.json`` é pulada; um processo por GPU, com reservas em ``<out>/claims``."""
    import torch

    require_frozen_a9(paths, params, "a9-gpu", allow_exploratory=exploratory)
    if limit and not exploratory:
        raise ValueError("limit só vale no modo exploratório")
    cfg = params["a3"]["finetune"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    env = environment(device)
    todo = [j for j in jobs(params["a9"]) if only is None or j.id in only]
    done, skipped, taken, failed, durations = [], [], [], {}, {}
    t0, cur, base, make = time.time(), None, None, None
    for j in todo:
        if (out_dir / "jobs" / j.id / "job.json").exists():
            skipped.append(j.id)
            continue
        est = float(np.median(durations[j.kind])) if durations.get(j.kind) else 0.0
        if (time.time() - t0 + est) / 3600 > max_hours:
            log.warning("A9 %s: orçamento de %.1f h esgotado; retome em outra sessão", worker, max_hours)
            break
        if not claim(out_dir, j.id, worker):
            taken.append(j.id)
            continue
        ts = time.time()
        try:
            if cur != j.encoder:                              # textos tokenizados uma vez por troca de encoder
                cur = None
                tok, make = _retry(lambda e=params["a8"]["encoders"][j.encoder]: (loader or load_real)(paths, e))
                base, cur = load_base(paths, params, tok, env, limit), j.encoder
            run_job(j, only_new(base) if j.kind == "emb" else base, make, cfg, params, device, out_dir, worker)
        except Exception as e:                                # uma tarefa que falha não derruba as outras; a reserva é liberada
            log.exception("A9 %s: %s FALHOU", worker, j.id)
            failed[j.id] = f"{type(e).__name__}: {e}"[:300]
            shutil.rmtree(out_dir / "claims" / j.id, ignore_errors=True)
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        durations.setdefault(j.kind, []).append(time.time() - ts)
        done.append(j.id)
        log.info("A9 %s: %s concluída em %.1f min", worker, j.id, (time.time() - ts) / 60)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return {"worker": worker, "done": done, "skipped": skipped, "taken_by_other": taken, "failed": failed, "env": env,
            "remaining": [j.id for j in todo if not (out_dir / "jobs" / j.id / "job.json").exists()]}
