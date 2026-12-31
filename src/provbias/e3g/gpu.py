"""Parte G do A10 (GPU: Colab ou Kaggle): BERTimbau ajustado sem cada artefato, com a receita e as sementes do A3.

O treino é o do A3 (``a3.finetune.train_one``), sem mudança. Só os textos variam: treino e validação usam a condição da
tarefa, e o detector é aplicado às condições de ``common.tests_for``. Um item que a condição não tocou usa exatamente o
texto original (= A3), como na parte L.

Por tarefa, em ``<out>/jobs/<id>/``: ``preds.parquet`` (P(falsa), uma coluna por célula ``treino>teste``), ``val.parquet``,
``rep_<teste>.npy`` (média da última camada, float16, na ordem de ``preds``) e ``job.json``, gravado por último. Em
``<out>/pesos/<id>/``: os pesos (``weights.save_weights``). Falha ao gravar pesos não derruba a tarefa.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a3.common import Job as A3Job
from provbias.a3.finetune import (
    _atomic_save,
    environment,
    fold_data,
    predict,
    prepare,
    train_one,
)
from provbias.a5.common import claim
from provbias.a8.gpu import _retry, load_real
from provbias.a9.common import a9_paths
from provbias.e3.common import coverage_path, texts_path
from provbias.e3.texts import squeeze
from provbias.e3g.common import Job, is_done, phase_jobs, placebo_jobs, require_frozen_e3g, tests_for
from provbias.e3g.weights import reload_check, save_weights
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)
MIN_FREE_GB = 2.0                                       # espaço que os pesos nunca ocupam (as predições vêm primeiro)


class Ids:
    """Textos tokenizados por condição, sob demanda, na ordem das linhas de ``base``."""

    def __init__(self, paths: Paths, base: dict[str, Any], tok, max_length: int):
        self.paths, self.rids, self.tok, self.n = paths, base["rids"], tok, max_length
        self._c = {"orig": base["ids"]}

    def __getitem__(self, cond: str) -> list[list[int]]:
        if cond not in self._c:
            t = pd.read_parquet(texts_path(self.paths), columns=["rid", cond]).set_index("rid")[cond].loc[self.rids]
            m = pd.read_parquet(coverage_path(self.paths), columns=["rid", f"{cond}|touched"]).set_index("rid")[f"{cond}|touched"].loc[self.rids].to_numpy()
            new = iter(self.tok([squeeze(x) for x in t[m]], truncation=True, max_length=self.n)["input_ids"] if m.any() else [])
            self._c[cond] = [next(new) if k else o for k, o in zip(m, self._c["orig"], strict=True)]
        return self._c[cond]


def subsample(splits: pd.DataFrame, corpus: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Teste do ambiente: ~``limit`` itens por fold e parte, com todas as fontes e rótulos."""
    k = ["protocol", "fold", "part"]
    s = splits[splits["protocol"].isin(["RG", "LODO", "NEW"])]
    s = s.assign(g=(corpus["source"].reindex(s["rid"]) + "|" + corpus["label"].reindex(s["rid"])).to_numpy())
    n = s.groupby(k)["g"].transform("nunique")
    order = s.sample(frac=1, random_state=0).groupby([*k, "g"]).cumcount()
    return s[order.reindex(s.index) < np.ceil(limit / n)].drop(columns="g")


def load_base(paths: Paths, params: dict[str, Any], job: Job, tok, env: dict, limit: int | None) -> dict[str, Any]:
    base = {**prepare(a9_paths(paths) if job.protocol == "NEW" else paths, params, tok), "env": env}
    base["texts"] = Ids(paths, base, tok, int(params["a3"]["finetune"]["max_length"]))
    if limit:
        base["splits"] = subsample(base["splits"], base["corpus"], limit)
    return base


def run_job(job: Job, base: dict[str, Any], make, params: dict[str, Any], device, out: Path, worker: str, weights: str) -> dict[str, Any]:
    cfg, master, enc = params["a3"]["finetune"], int(params["seed"]), params["a8"]["encoders"][job.encoder]
    d, files, t0 = out / "jobs" / job.id, {}, time.time()
    d.mkdir(parents=True, exist_ok=True)

    def save(name: str, fn) -> None:
        _atomic_save(fn, d / name)
        files[name] = d / name

    a3 = A3Job(job.protocol, job.fold, "F1", job.replicate)                                        # semente = A3
    X, pad = base["texts"], base["pad_id"]
    data = {**base, **fold_data(a3, base["corpus"], base["splits"], base["pos"], master), "ids": X[job.cond]}
    attempts = []
    for attempt in range(int(cfg["max_restarts"]) + 1):
        res = train_one(a3, data, cfg, master, make, device, attempt)
        attempts.append({k: res[k] for k in ("seed", "attempt", "best_epoch", "best_val_macro_f1", "degenerate", "curve")})
        if not res["degenerate"]:
            break
        log.warning("E3G %s: degenerado (uma classe na validação em todas as épocas), tentativa %d", job.id, attempt)
    model, t1 = res["model"], time.time()
    P = {"rid": data["te_rid"]}
    for t in tests_for(job, params):
        p, rep, _ = predict(model, X[t], data["te"], pad, device, cfg)
        if not (np.isfinite(p).all() and np.isfinite(rep).all()):
            raise RuntimeError(f"{job.id}>{t}: saída não finita")
        P[f"{job.cond}>{t}"] = p
        if not t.startswith("p_") or t == job.cond:
            save(f"rep_{t}.npy", lambda f, r=rep: np.save(f, r.astype(np.float16)))
    save("preds.parquet", lambda f: pd.DataFrame(P).to_parquet(f, index=False))
    p_va, _, _ = predict(model, data["ids"], data["va"], pad, device, cfg)
    save("val.parquet", lambda f: pd.DataFrame({"rid": base["rids"][data["va"]], "score": p_va}).to_parquet(f, index=False))
    rec: dict[str, Any] = {"job": job.__dict__ | {"id": job.id}, "env": base["env"], "worker": worker, "config": cfg, "encoder": enc, "attempts": attempts,
                           "seed": res["seed"], "degenerate": res["degenerate"], "best_epoch": res["best_epoch"], "best_val_macro_f1": res["best_val_macro_f1"],
                           "steps": res["steps"], "n_train": len(data["tr"]), "n_val": len(data["va"]), "n_test": len(data["te"]),
                           "train_seconds": res["train_seconds"], "infer_seconds": time.time() - t1}
    rec["weights"] = _weights(job, model, data, X, pad, params, device, out / "pesos" / job.id, enc, res, weights)
    rec |= {"seconds": time.time() - t0, "sha256": {k: sha256_file(v) for k, v in files.items()}}
    _atomic_save(lambda f: f.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8"), d / "job.json")
    del model, res
    return rec


def _weights(job: Job, model, data, X, pad, params, device, d: Path, enc, res, mode: str) -> dict[str, Any]:
    """Grava os pesos e confere que o arquivo reproduz os escores. Nunca derruba a tarefa: o motivo fica em ``job.json``."""
    if mode == "nao":
        return {"salvo": False, "motivo": "desligado"}
    cfg = params["a3"]["finetune"]
    try:
        d.parent.mkdir(parents=True, exist_ok=True)
        need = sum(v.numel() for v in model.state_dict().values()) * (2 if mode == "fp16" else 4) / 1e9
        free = shutil.disk_usage(d.parent).free / 1e9
        if free < need + MIN_FREE_GB:
            raise OSError(f"disco com {free:.1f} GB livres")
        info = {**job.__dict__, "id": job.id, "encoder": enc, "nome_encoder": job.encoder, "max_length": int(cfg["max_length"]), "seed": res["seed"],
                "best_epoch": res["best_epoch"], "best_val_macro_f1": res["best_val_macro_f1"]}
        w = save_weights(model, d, info, mode)
        w["releitura"] = reload_check(model, d, X[job.cond], data["te"][: int(params["e3g"]["weights_check_items"])], pad, device, cfg)
        return {"salvo": True, **w}
    except Exception as e:
        log.exception("E3G %s: pesos NÃO gravados (as predições estão salvas)", job.id)
        shutil.rmtree(d, ignore_errors=True)
        return {"salvo": False, "motivo": f"{type(e).__name__}: {e}"[:200]}


def run_gpu(paths: Paths, params: dict[str, Any], out: Path, phase: str = "principal", max_hours: float = 11.0, only: list[str] | None = None,
            exploratory: bool = False, worker: str = "w0", device=None, loader=None, limit: int | None = None, weights: str = "fp16") -> dict[str, Any]:
    """Retomável: tarefa com ``job.json`` é pulada; um processo por GPU, com reservas em ``<out>/claims``."""
    import torch

    require_frozen_e3g(paths, params, "e3g-gpu", allow_exploratory=exploratory)
    if limit and not exploratory:
        raise ValueError("limit só vale no modo exploratório")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    env = environment(device)
    # no teste do ambiente não há 50 ajustes para aplicar a regra do placebo: valem todos os placebos
    every = placebo_jobs(params, ["comp", "meta", "marc", "ent"]) if phase == "placebo" and limit else phase_jobs(paths, params, out, phase)
    todo = [j for j in every if only is None or j.id in only]
    done, skipped, taken, failed, durations = [], [], [], {}, []
    t0, cur, base, make = time.time(), None, None, None
    for j in todo:
        if is_done(out, j):
            skipped.append(j.id)
            continue
        if (time.time() - t0 + (float(np.median(durations)) if durations else 0.0)) / 3600 > max_hours:
            log.warning("E3G %s: orçamento de %.1f h esgotado; retome em outra sessão", worker, max_hours)
            break
        if not claim(out, j.id, worker):
            taken.append(j.id)
            continue
        ts = time.time()
        try:
            key = (j.encoder, j.protocol == "NEW")
            if cur != key:
                cur = base = None
                tok, make = _retry(lambda e=params["a8"]["encoders"][j.encoder]: (loader or load_real)(paths, e))
                base, cur = load_base(paths, params, j, tok, env, limit), key
            run_job(j, base, make, params, device, out, worker, weights)
        except Exception as e:                                # uma tarefa que falha não derruba as outras; a reserva é liberada
            log.exception("E3G %s: %s FALHOU", worker, j.id)
            failed[j.id] = f"{type(e).__name__}: {e}"[:300]
            shutil.rmtree(out / "claims" / j.id, ignore_errors=True)
        else:
            durations.append(time.time() - ts)
            done.append(j.id)
            log.info("E3G %s: %s concluída em %.1f min", worker, j.id, durations[-1] / 60)
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return {"worker": worker, "phase": phase, "done": done, "skipped": skipped, "taken_by_other": taken, "failed": failed, "env": env,
            "remaining": [j.id for j in todo if not is_done(out, j)]}
