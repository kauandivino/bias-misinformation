"""Ajuste fino com mitigação do atalho de proveniência (adendo A5; roda em GPU: Kaggle).

Receita IDÊNTICA à do A3 (``params.yaml → a3.finetune``: arquitetura, textos L0, otimizador,
cronograma, lotes, seleção da época pelo macro-F1 na validação ID, regra de instabilidade). Só muda o
objetivo de treino (``provbias.a5.losses``):

- ``erm`` — o objetivo do A3 (entropia cruzada com pesos de classe balanceados). Usado na sanidade
  (reproduzir o A3 com a mesma semente) e nas réplicas de semente do LODO;
- ``rw``  — entropia cruzada ponderada por item, ``n_s / (2 n_{s,y})``; sem pesos de classe;
- ``poe`` — entropia cruzada de ``log_softmax(principal) + log P(y | s)``; sem pesos de classe;
- ``adv`` — objetivo do ERM + entropia cruzada de um adversário de fonte (MLP 768→256→K, pesos de
  fonte balanceados) que lê a representação do detector através de uma inversão de gradiente com
  coeficiente ``λ_p`` (cronograma de Ganin); o adversário tem taxa de aprendizado ``lr_mult`` × a base;
- ``dro`` — Group DRO (grupos fonte × rótulo; η fixo) sobre a entropia cruzada por item.

Números aleatórios comuns: TODOS os métodos usam, em cada fold, a semente do ajuste do A3 no mesmo
fold (``derive_seed(seed, "a3", protocolo, fold, "F1", réplica, tentativa)``): mesma inicialização da
cabeça e mesma ordem de lotes. O ERM com réplica 0 reproduz, portanto, o próprio ajuste do A3.

Saídas por tarefa em ``<out>/jobs/<id>/``: ``preds.parquet`` (P(falsa) no teste, época escolhida),
``preds_epochs.parquet`` (P(falsa) no teste em TODAS as épocas; só para a análise exploratória da regra
de seleção), opcionalmente ``last.npy`` + ``rids.parquet`` (última camada, todos os itens) e, por
último, ``job.json`` (marca de conclusão, com curva de validação, hashes, versões e configuração).
Com várias GPUs, um processo por GPU reserva tarefas em ``<out>/claims/`` (``common.claim``).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a3.finetune import _atomic_save, environment, prepare
from provbias.a5 import losses as L
from provbias.a5.common import Job, claim, folds_for, frozen_weights_sha256, jobs, require_frozen_a5
from provbias.experiments.common import iter_folds
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


# ----------------------------------------------------------------------------------- dados
def fold_data(job: Job, corpus: pd.DataFrame, splits: pd.DataFrame, pos: pd.Series) -> dict:
    tr, va, te = next((t, v, s) for f, t, v, s in iter_folds(corpus, splits, job.protocol) if str(f) == job.fold)
    sources = sorted(tr["source"].unique())
    code = {s: i for i, s in enumerate(sources)}
    s_va = va["source"].map(code)
    if s_va.isna().any():
        raise ValueError(f"{job.id}: validação com fonte ausente do treino")
    return {"tr": pos.loc[tr.index].to_numpy(), "va": pos.loc[va.index].to_numpy(), "te": pos.loc[te.index].to_numpy(),
            "y_tr": (tr["label"].to_numpy() == "fake").astype(int), "y_va": (va["label"].to_numpy() == "fake").astype(int),
            "s_tr": tr["source"].map(code).to_numpy().astype(int), "s_va": s_va.to_numpy().astype(int),
            "sources": sources, "te_rid": te["rid"].to_numpy()}


def worst_group_accuracy(y: np.ndarray, p: np.ndarray, s: np.ndarray, min_group: int) -> float:
    """Menor acurácia (limiar 0,5) entre os grupos (fonte, rótulo) com pelo menos ``min_group`` itens."""
    pred = (p >= 0.5).astype(int)
    accs = [float((pred[m] == y[m]).mean()) for g in np.unique(s * 2 + y)
            if (m := (s * 2 + y) == g).sum() >= min_group]
    return min(accs) if accs else float("nan")


def _auroc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


# ----------------------------------------------------------------------------------- uma tarefa
def train_one(job: Job, data: dict, cfg: dict, a5: dict, master: int, make_encoder, device, attempt: int = 0) -> dict:
    import torch
    import torch.nn.functional as F

    from provbias.a3.finetune import (
        _autocast,
        build_detector,
        collate,
        macro_f1_binary,
        predict,
        train_batches,
    )

    seed = derive_seed(master, "a3", job.protocol, job.fold, "F1", job.replicate, attempt)   # = A3 (CRN)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = data["tr"], data["va"], data["te"]
    y_tr, y_va, s_tr, s_va = data["y_tr"], data["y_va"], data["s_tr"], data["s_va"]
    model = build_detector(make_encoder(), float(cfg["dropout"])).to(device)
    ids, pad = data["ids"], data["pad_id"]
    counts = np.bincount(y_tr, minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError(f"{job.id}: treino sem uma das classes")
    K = len(data["sources"])
    method = job.method
    mc = dict(a5["methods"].get(method, {}) or {})
    info: dict[str, Any] = {"sources": data["sources"]}
    s_tr_t = torch.tensor(s_tr, dtype=torch.long, device=device)
    adv = None
    if method in ("erm", "adv"):
        weights = torch.tensor(len(y_tr) / (2 * counts), dtype=torch.float32, device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    elif method == "rw":
        w_np = L.source_label_weights(s_tr, y_tr)
        w_item = torch.tensor(w_np, dtype=torch.float32, device=device)
        info["single_class_sources"] = [data["sources"][k] for k in range(K)
                                        if len(np.unique(y_tr[s_tr == k])) < 2]
        info["weights_by_group"] = {f"{data['sources'][k]}|{c}": float(w_np[(s_tr == k) & (y_tr == c)][0])
                                    for k in range(K) for c in (0, 1) if ((s_tr == k) & (y_tr == c)).any()}
    elif method == "poe":
        lp = L.source_prior_logp(s_tr, y_tr, K, float(mc.get("smoothing", 1.0)))
        logprior = torch.tensor(lp, dtype=torch.float32, device=device)
        info["prior_fake"] = {data["sources"][k]: float(np.exp(lp[k, 1])) for k in range(K)}
    elif method == "dro":
        dro = L.GroupDRO(2 * K, float(mc["eta"]), device)
    else:
        raise ValueError(method)
    if method == "adv":   # criado DEPOIS do detector: a cabeça tem a mesma inicialização do ERM
        adv = L.build_adversary(model.head.in_features, K, int(mc["hidden"]), float(mc["dropout"])).to(device)
        src_w = torch.tensor(L.balanced_class_weights(s_tr, K), dtype=torch.float32, device=device)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": float(cfg["weight_decay"])},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0}]
    if adv is not None:
        lr_a = float(cfg["lr"]) * float(mc["lr_mult"])
        groups += [{"params": [p for n, p in adv.named_parameters() if not n.endswith("bias")],
                    "weight_decay": float(cfg["weight_decay"]), "lr": lr_a},
                   {"params": [p for n, p in adv.named_parameters() if n.endswith("bias")], "weight_decay": 0.0, "lr": lr_a}]
    opt = torch.optim.AdamW(groups, lr=float(cfg["lr"]))
    lengths = np.array([len(ids[i]) for i in tr])
    n_steps = int(cfg["epochs"]) * int(np.ceil(len(tr) / int(cfg["batch_size"])))
    warm = int(round(float(cfg["warmup_ratio"]) * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (n_steps - s) / max(1, n_steps - warm)))
    use_scaler = str(device).startswith("cuda") and cfg.get("fp16", True)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    min_group = int(a5["val_min_group"])
    curve, best, test_by_epoch = [], (-np.inf, None, None), []
    t0 = time.time()
    step = 0
    for epoch in range(int(cfg["epochs"])):
        model.train()
        if adv is not None:
            adv.train()
        tot, tot_aux, nb = 0.0, 0.0, 0
        for b in train_batches(lengths, int(cfg["batch_size"]), int(cfg["megabatch"]), rng):
            x, m = collate(ids, tr[b], pad, device)
            yb = torch.tensor(y_tr[b], dtype=torch.long, device=device)
            bt = torch.as_tensor(b, dtype=torch.long, device=device)
            with _autocast(device, cfg):
                logits, pooled = model(x, m)
                if method == "erm":
                    loss = loss_fn(logits.float(), yb)
                elif method == "rw":
                    li = F.cross_entropy(logits.float(), yb, reduction="none")
                    wb = w_item[bt]
                    loss = (wb * li).sum() / wb.sum()
                elif method == "poe":
                    loss = L.poe_loss(logits.float(), logprior[s_tr_t[bt]], yb)
                elif method == "dro":
                    li = F.cross_entropy(logits.float(), yb, reduction="none")
                    loss = dro.loss(li, s_tr_t[bt] * 2 + yb)
                else:  # adv
                    lam = L.ganin_lambda(step / max(1, n_steps), float(mc["lambda_max"]), float(mc["gamma"]))
                    d = adv(L.grad_reverse(pooled, lam))
                    aux = F.cross_entropy(d.float(), s_tr_t[bt], weight=src_w)
                    loss = loss_fn(logits.float(), yb) + aux
                    tot_aux += float(aux.detach())
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
                if adv is not None:
                    torch.nn.utils.clip_grad_norm_(adv.parameters(), float(cfg["max_grad_norm"]))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
                if adv is not None:
                    torch.nn.utils.clip_grad_norm_(adv.parameters(), float(cfg["max_grad_norm"]))
                opt.step()
            sched.step()
            step += 1
            tot += float(loss.detach())
            nb += 1
        p_va, z_va, _ = predict(model, ids, va, pad, device, cfg)
        f1 = macro_f1_binary(y_va, p_va)
        single = bool(((p_va >= 0.5).all()) or ((p_va < 0.5).all()))
        row = {"epoch": epoch + 1, "train_loss": tot / max(nb, 1), "val_macro_f1": f1, "val_single_class": single,
               "val_auroc": _auroc(y_va, p_va), "val_worst_group_acc": worst_group_accuracy(y_va, p_va, s_va, min_group)}
        if adv is not None:
            adv.eval()
            with torch.inference_mode():
                pr = adv(torch.as_tensor(z_va, device=device)).argmax(1).cpu().numpy()
            row["adv_aux_loss"] = tot_aux / max(nb, 1)
            row["adv_val_balanced_acc"] = float(np.mean([(pr[s_va == k] == k).mean() for k in np.unique(s_va)]))
            row["adv_lambda_end"] = L.ganin_lambda(step / max(1, n_steps), float(mc["lambda_max"]), float(mc["gamma"]))
        if method == "dro":
            row["dro_q"] = {f"{data['sources'][g // 2]}|{g % 2}": float(v) for g, v in enumerate(dro.q.cpu().numpy())}
        p_te, _, _ = predict(model, ids, te, pad, device, cfg)
        test_by_epoch.append(p_te)
        row["seconds"] = time.time() - t0
        curve.append(row)
        log.info("A5 %s época %d: perda %.4f, val macro-F1 %.4f, pior grupo %.3f", job.id, epoch + 1, row["train_loss"],
                 f1, row["val_worst_group_acc"])
        if f1 > best[0]:
            best = (f1, epoch + 1, {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return {"model": model, "seed": seed, "attempt": attempt, "best_epoch": best[1], "best_val_macro_f1": best[0],
            "curve": curve, "degenerate": all(c["val_single_class"] for c in curve), "steps": step,
            "train_seconds": time.time() - t0, "test_by_epoch": test_by_epoch, "info": info}


def run_job(job: Job, base: dict, cfg: dict, a5: dict, master: int, make_encoder, device, out_dir: Path,
            worker: str = "w0") -> dict:
    from provbias.a3.finetune import predict

    d = out_dir / "jobs" / job.id
    d.mkdir(parents=True, exist_ok=True)
    data = {**base, **fold_data(job, base["corpus"], base["splits"], base["pos"])}
    attempts = []
    for attempt in range(int(cfg["max_restarts"]) + 1):
        res = train_one(job, data, cfg, a5, master, make_encoder, device, attempt)
        attempts.append({k: res[k] for k in ("seed", "attempt", "best_epoch", "best_val_macro_f1", "degenerate", "curve")})
        if not res["degenerate"]:
            break
        log.warning("A5 %s: degenerado (uma classe na validação em todas as épocas), tentativa %d", job.id, attempt)
    model, files = res["model"], {}
    t1 = time.time()
    te_rid = data["te_rid"]
    pr = pd.DataFrame({"protocol": job.protocol, "fold": job.fold, "rid": te_rid,
                       "score": res["test_by_epoch"][res["best_epoch"] - 1]})
    _atomic_save(lambda p: pr.to_parquet(p, index=False), d / "preds.parquet")
    files["preds.parquet"] = d / "preds.parquet"
    pe = pd.concat([pd.DataFrame({"protocol": job.protocol, "fold": job.fold, "rid": te_rid, "epoch": e + 1, "score": s})
                    for e, s in enumerate(res["test_by_epoch"])], ignore_index=True)
    _atomic_save(lambda p: pe.to_parquet(p, index=False), d / "preds_epochs.parquet")
    files["preds_epochs.parquet"] = d / "preds_epochs.parquet"
    if job.store == "last":
        allidx = np.arange(len(data["ids"]))
        _, last, _ = predict(model, data["ids"], allidx, data["pad_id"], device, cfg)
        _atomic_save(lambda p: np.save(p, last), d / "last.npy")
        files["last.npy"] = d / "last.npy"
        _atomic_save(lambda p: pd.DataFrame({"rid": base["rids"]}).to_parquet(p, index=False), d / "rids.parquet")
        files["rids.parquet"] = d / "rids.parquet"
    rec = {"job": job.__dict__ | {"id": job.id}, "attempts": attempts, "final_attempt": res["attempt"],
           "seed": res["seed"], "best_epoch": res["best_epoch"], "best_val_macro_f1": res["best_val_macro_f1"],
           "degenerate": res["degenerate"], "steps": res["steps"], "train_seconds": res["train_seconds"],
           "infer_seconds": time.time() - t1, "n_train": len(data["tr"]), "n_val": len(data["va"]),
           "n_test": len(data["te"]), "env": base["env"], "worker": worker, "config": cfg,
           "method_config": a5["methods"].get(job.method), "val_min_group": a5["val_min_group"], "info": res["info"],
           "sha256": {k: sha256_file(v) for k, v in files.items()}}
    _atomic_save(lambda p: p.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8"),
                 d / "job.json")
    del model
    return rec


# ----------------------------------------------------------------------------------- execução
def run_finetune(paths: Paths, params: dict[str, Any], out_dir: Path, max_hours: float = 11.0,
                 only: list[str] | None = None, exploratory: bool = False, make_encoder=None, tokenizer=None,
                 device=None, worker: str = "w0") -> tuple[list, dict]:
    import torch

    require_frozen_a5(paths, params, "a5-finetune", allow_exploratory=exploratory)
    master = int(params["seed"])
    cfg = params["a3"]["finetune"]          # receita do A3, sem mudança
    a5 = params["a5"]
    enc_cfg = params["encoders"][a5["base"]]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    if make_encoder is None:  # modelo real: revisão fixada, pesos conferidos contra o congelado
        from transformers import AutoModel, AutoTokenizer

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
    todo = [j for j in jobs(params, folds_for(params, base["splits"])) if only is None or j.id in only]
    t0, done, skipped, taken, durations = time.time(), [], [], [], []
    for j in todo:
        if (out_dir / "jobs" / j.id / "job.json").exists():
            skipped.append(j.id)
            continue
        est = float(np.median(durations)) if durations else 0.0
        if (time.time() - t0 + est) / 3600 > max_hours:
            log.warning("A5 %s: orçamento de %.1f h esgotado; retome em outra sessão", worker, max_hours)
            break
        if not claim(out_dir, j.id, worker):
            taken.append(j.id)
            continue
        ts = time.time()
        run_job(j, base, cfg, a5, master, make_encoder, device, out_dir, worker)
        durations.append(time.time() - ts)
        done.append(j.id)
        log.info("A5 %s: %s concluída em %.1f min", worker, j.id, durations[-1] / 60)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    remaining = [j.id for j in todo if not (out_dir / "jobs" / j.id / "job.json").exists()]
    return [], {"worker": worker, "done": done, "skipped": skipped, "taken_by_other": taken, "remaining": remaining,
                "env": base["env"]}
