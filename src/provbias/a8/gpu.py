"""Parte G: treino dos detectores novos (GPU: Kaggle ou Colab).

O treino é o do A5, SEM mudança (``a5.train.train_one``: receita do A3, objetivos ``erm`` e ``poe``,
semente derivada do fold e da réplica). Só muda o encoder (``params.a8.encoders``) e a réplica (r1, r2).
Tarefas (``a8.common.jobs``):

- ``emb``: média da última camada do encoder CONGELADO, textos L0, precisão simples (= A1), todos os itens;
- ``fit``: detector no LODO. Grava as probabilidades no teste e a REPRESENTAÇÃO interna (média da última
  camada ajustada) dos itens da fonte deixada de fora, que o A5 não guardou;
- ``fit`` com ``adapt``: além disso, continua o ajuste fino do detector em k rótulos da fonte nova, nos
  MESMOS sorteios usados pela análise, e grava os escores num subconjunto fixo de avaliação (leitura R7).

Nenhum rótulo da fonte deixada de fora entra no treino do detector; os k rótulos só entram na adaptação.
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

from provbias.a3.finetune import (
    _atomic_save,
    _autocast,
    build_detector,
    collate,
    environment,
    predict,
    prepare,
)
from provbias.a4.engine import kdraw
from provbias.a5.common import claim
from provbias.a5.train import fold_data, train_one
from provbias.a8.common import Job, jobs, require_frozen_a8
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


# ----------------------------------------------------------------------------------- encoders
def load_real(paths: Paths, enc: dict[str, Any], check: bool = True):
    """(tokenizer, fábrica do encoder), na revisão fixada e com os pesos conferidos."""
    from transformers import AutoModel, AutoTokenizer

    from provbias.encoders.embed import weights_sha256

    cache = paths.root / "models" / "hf_cache"
    kw = {"revision": enc["revision"], "cache_dir": str(cache)}
    tok = AutoTokenizer.from_pretrained(enc["hf_id"], **kw)
    got = weights_sha256(enc, cache)
    if check and got != enc["weights_sha256"]:
        raise RuntimeError(f"{enc['hf_id']}: pesos ({got[:12]}…) diferem dos congelados ({enc['weights_sha256'][:12]}…)")

    def make():
        import torch

        m = AutoModel.from_pretrained(enc["hf_id"], use_safetensors=bool(enc.get("use_safetensors", False)),
                                      dtype=torch.float32, **kw)     # alguns repositórios gravam em meia precisão
        if enc.get("gradient_checkpointing"):                        # mesma conta, menos memória
            m.gradient_checkpointing_enable()
        return m

    return tok, make


def _retry(fn, tries: int = 6, wait: float = 30.0):
    """O Hugging Face limita requisições anônimas (HTTP 429): tenta de novo, com espera crescente."""
    for i in range(tries):
        try:
            return fn()
        except (OSError, ConnectionError) as e:               # inclui os erros HTTP do huggingface_hub
            if i == tries - 1:
                raise
            log.warning("falha ao carregar o modelo (%s); nova tentativa em %.0f s", type(e).__name__, wait * (i + 1))
            time.sleep(wait * (i + 1))


# ----------------------------------------------------------------------------------- adaptação
def adapt_plan(rids: np.ndarray, source: str, a: dict[str, Any], master: int) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Posições (em ``rids`` ORDENADOS) do subconjunto de avaliação e dos k rotulados de cada sorteio. Os
    sorteios são os sorteios pontuais do A4–A8 (mesma semente), para comparação pareada."""
    c, n = a["adapt"], rids.size
    if (np.sort(rids) != rids).any():
        raise ValueError("rids fora de ordem")
    rng = np.random.default_rng(derive_seed(master, "a8", "adapt_eval", source))
    ev = np.sort(rng.choice(n, size=min(int(c["n_eval"]), n), replace=False))
    draws = {(int(k), r): kdraw(np.arange(n), int(k), np.random.default_rng(derive_seed(master, "a4", "point", "K", source, int(k), r))).cal_pos
             for k in c["k"] for r in range(int(c["n_draws"]))}
    return ev, draws


def adapt_one(model, state: dict, ids, items: np.ndarray, y: np.ndarray, pad: int, cfg: dict, c: dict, seed: int, device) -> None:
    """Continua o ajuste fino a partir de ``state`` nos itens rotulados (passos fixos, sem validação)."""
    import torch

    model.load_state_dict(state)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n1 = y.sum()
    w = torch.tensor([y.size / (2 * (y.size - n1)), y.size / (2 * n1)], dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=float(c["lr"]), weight_decay=float(cfg["weight_decay"]))
    steps, bs = int(c["steps"]), min(int(c["batch_size"]), y.size)
    warm = max(1, round(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0) if str(device).startswith("cuda") and cfg.get("fp16", True) else None
    model.train()
    queue = np.empty(0, dtype=int)
    for _ in range(steps):
        if queue.size < bs:
            queue = np.concatenate([queue, rng.permutation(y.size)])
        b, queue = queue[:bs], queue[bs:]
        x, m = collate(ids, items[b], pad, device)
        with _autocast(device, cfg):
            loss = loss_fn(model(x, m)[0].float(), torch.tensor(y[b], dtype=torch.long, device=device))
        opt.zero_grad(set_to_none=True)
        (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()


def run_adaptation(job: Job, model, data: dict, cfg: dict, a: dict, master: int, device) -> tuple[pd.DataFrame, pd.DataFrame]:
    order = np.argsort(data["te_rid"], kind="stable")
    rids, rows = data["te_rid"][order], data["te"][order]
    y = (data["corpus"].loc[rids, "label"].to_numpy() == "fake").astype(int)
    ev, draws = adapt_plan(rids, job.fold, a, master)
    state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    out, lab = [], []
    for (k, r), cal in draws.items():
        lab.append(pd.DataFrame({"k": k, "draw": r, "rid": rids[cal]}))
        if y[cal].min() == y[cal].max():
            continue                                            # uma classe só: nada a aprender
        seed = derive_seed(master, "a8", "adapt", job.encoder, job.fold, job.replicate, k, r)
        adapt_one(model, state, data["ids"], rows[cal], y[cal], data["pad_id"], cfg, a["adapt"], seed, device)
        p, _, _ = predict(model, data["ids"], rows[ev], data["pad_id"], device, cfg)
        out.append(pd.DataFrame({"k": k, "draw": r, "rid": rids[ev], "score": p.astype(np.float32)}))
    model.load_state_dict(state)
    return pd.concat(out, ignore_index=True), pd.concat(lab, ignore_index=True)


# ----------------------------------------------------------------------------------- tarefas
def run_job(job: Job, base: dict, make, cfg: dict, params: dict[str, Any], device, out_dir: Path, worker: str) -> dict:
    a, master = params["a8"], int(params["seed"])
    d = out_dir / "jobs" / job.id
    d.mkdir(parents=True, exist_ok=True)
    files, t0 = {}, time.time()

    def save(name: str, fn) -> None:
        _atomic_save(fn, d / name)
        files[name] = d / name

    rec: dict[str, Any] = {"job": job.__dict__ | {"id": job.id}, "env": base["env"], "worker": worker, "config": cfg,
                           "encoder": a["encoders"][job.encoder]}
    if job.kind == "emb":
        model = build_detector(make(), 0.0).to(device)
        _, last, _ = predict(model, base["ids"], np.arange(len(base["ids"])), base["pad_id"], device, {**cfg, "fp16": False})
        if not np.isfinite(last).all():
            raise RuntimeError(f"{job.id}: embedding não finito")
        save("last.npy", lambda p: np.save(p, last))
        save("rids.parquet", lambda p: pd.DataFrame({"rid": base["rids"]}).to_parquet(p, index=False))
        rec["n"] = len(last)
    else:
        data = {**base, **fold_data(job, base["corpus"], base["splits"], base["pos"])}
        attempts = []
        for attempt in range(int(cfg["max_restarts"]) + 1):
            res = train_one(job, data, cfg, params["a5"], master, make, device, attempt)
            attempts.append({k: res[k] for k in ("seed", "attempt", "best_epoch", "best_val_macro_f1", "degenerate", "curve")})
            if not res["degenerate"]:
                break
            log.warning("A8 %s: degenerado, tentativa %d", job.id, attempt)
        model = res["model"]
        p_te, rep, _ = predict(model, data["ids"], data["te"], data["pad_id"], device, cfg)
        if not (np.isfinite(p_te).all() and np.isfinite(rep).all()):
            raise RuntimeError(f"{job.id}: saída não finita")
        save("preds.parquet", lambda p: pd.DataFrame({"rid": data["te_rid"], "score": p_te}).to_parquet(p, index=False))
        save("rep.npy", lambda p: np.save(p, rep.astype(np.float16)))
        rec |= {"attempts": attempts, "degenerate": res["degenerate"], "best_epoch": res["best_epoch"], "steps": res["steps"],
                "best_val_macro_f1": res["best_val_macro_f1"], "train_seconds": res["train_seconds"], "info": res["info"],
                "n_train": len(data["tr"]), "n_test": len(data["te"])}
        if job.adapt:
            t1 = time.time()
            A, L = run_adaptation(job, model, data, cfg, a, master, device)
            save("adapt.parquet", lambda p: A.to_parquet(p, index=False))
            save("adapt_labels.parquet", lambda p: L.to_parquet(p, index=False))
            rec["adapt_seconds"] = time.time() - t1
    rec |= {"seconds": time.time() - t0, "sha256": {k: sha256_file(v) for k, v in files.items()}}
    _atomic_save(lambda p: p.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8"), d / "job.json")
    del model
    return rec


def subsample_splits(splits: pd.DataFrame, corpus: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Teste do ambiente: ~``limit`` itens por fold e parte, com todas as fontes presentes em cada parte."""
    sp = splits[splits["protocol"] == "LODO"].assign(source=lambda d: corpus["source"].reindex(d["rid"]).to_numpy())
    n_src = sp.groupby(["fold", "part"])["source"].transform("nunique")
    order = sp.sample(frac=1, random_state=0).groupby(["fold", "part", "source"]).cumcount()
    return sp[order.reindex(sp.index) < np.ceil(limit / n_src)].drop(columns="source")


def run_gpu(paths: Paths, params: dict[str, Any], out_dir: Path, tier: str = "nucleo", max_hours: float = 11.0,
            only: list[str] | None = None, exploratory: bool = False, worker: str = "w0", device=None, loader=None,
            limit: int | None = None) -> dict:
    """``limit`` (só exploratório): poucos itens por parte, para testar o ambiente em minutos."""
    import torch

    require_frozen_a8(paths, params, "a8-gpu", allow_exploratory=exploratory)
    if limit and not exploratory:
        raise ValueError("limit só vale no modo exploratório")
    cfg, a = params["a3"]["finetune"], params["a8"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    env = environment(device)
    todo = [j for j in jobs(a, tier) if only is None or j.id in only]
    done, skipped, taken, failed, durations = [], [], [], {}, {}
    t0, cur, base, make = time.time(), None, None, None
    for j in todo:
        if (out_dir / "jobs" / j.id / "job.json").exists():
            skipped.append(j.id)
            continue
        est = float(np.median(durations[j.kind])) if durations.get(j.kind) else 0.0
        if (time.time() - t0 + est) / 3600 > max_hours:
            log.warning("A8 %s: orçamento de %.1f h esgotado; retome em outra sessão", worker, max_hours)
            break
        if not claim(out_dir, j.id, worker):
            taken.append(j.id)
            continue
        ts = time.time()
        try:
            if cur != j.encoder:                              # textos tokenizados uma vez por encoder
                cur = None
                tok, make = _retry(lambda e=a["encoders"][j.encoder]: (loader or load_real)(paths, e))
                base = {**prepare(paths, params, tok), "env": env}
                if limit:
                    base["splits"] = subsample_splits(base["splits"], base["corpus"], limit)
                cur = j.encoder
            run_job(j, base, make, cfg, params, device, out_dir, worker)
        except Exception as e:                                # uma tarefa que falha não derruba as outras; a reserva é liberada
            log.exception("A8 %s: %s FALHOU", worker, j.id)
            failed[j.id] = f"{type(e).__name__}: {e}"[:300]
            shutil.rmtree(out_dir / "claims" / j.id, ignore_errors=True)
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        durations.setdefault(j.kind, []).append(time.time() - ts)
        done.append(j.id)
        log.info("A8 %s: %s concluída em %.1f min", worker, j.id, (time.time() - ts) / 60)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return {"worker": worker, "tier": tier, "done": done, "skipped": skipped, "taken_by_other": taken, "failed": failed, "env": env,
            "remaining": [j.id for j in todo if not (out_dir / "jobs" / j.id / "job.json").exists()]}
