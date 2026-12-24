"""Importação e verificação das saídas do ajuste fino (adendo A3) e aplicação do avaliador CONGELADO.

Lê o diretório baixado do Kaggle/Colab (``<src>/jobs/<id>/``) SEM copiá-lo e:
1. confere que TODAS as tarefas pré-registradas estão concluídas e que o SHA-256 de cada arquivo bate
   com o ``job.json`` gravado na GPU (V4);
2. confere cobertura: cada item de teste do RG e do LODO aparece uma vez, com as mesmas chaves das
   predições do A1; probabilidades finitas em [0, 1]; ``rids.parquet`` na ordem do corpus (V2);
3. monta ``data/processed/encoders/<rep_ft>/predictions/e2.parquet`` no formato do E2: ``score_F1`` e
   ``score_B4`` do ajuste fino e ``score_B0``/``score_B1`` do A1 (independentes da representação);
4. aplica ``provbias.experiments.hypotheses.evaluate_e2`` SEM alteração (H2·F e H3a·F; H3b e H3c não
   se aplicam, pois a matriz não tem WP nem R);
5. resume o treino (épocas, reinícios, tempos, GPU) e a variabilidade entre sementes (RG fold 0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a3.common import Job, jobs, results_root
from provbias.encoders.common import FamilyPaths
from provbias.eval.metrics import binary_metrics, intra_source_auroc, to_binary
from provbias.experiments.common import load_inputs
from provbias.experiments.hypotheses import evaluate_e2
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table


def expected_jobs(paths: Paths, params: dict[str, Any]) -> list[Job]:
    _, splits = load_inputs(paths)
    m = params["a3"]["matrix"]
    protos = {j["protocol"] for j in m["jobs"]} | {m["seed_replicates"]["protocol"]}
    folds = {p: sorted(splits.loc[splits["protocol"] == p, "fold"].astype(str).unique()) for p in protos}
    return jobs(params, folds)


def load_job(src: Path, job: Job) -> dict:
    d = src / "jobs" / job.id
    f = d / "job.json"
    if not f.exists():
        raise RuntimeError(f"tarefa {job.id} não concluída em {src}")
    rec = json.loads(f.read_text(encoding="utf-8"))
    for name, h in rec["sha256"].items():
        if sha256_file(d / name) != h:
            raise RuntimeError(f"{job.id}/{name}: SHA-256 difere do registrado na GPU")
    return rec


def run_integrate(paths: Paths, params: dict[str, Any], src: Path, exploratory: bool = False) -> tuple[list, dict]:
    rep = params["a3"]["representation"]
    corpus, _ = load_inputs(paths)
    a1 = pd.read_parquet(FamilyPaths(paths.root, rep=params["a1"]["representation"]).processed / "predictions" / "e2.parquet")
    exp = expected_jobs(paths, params)
    recs = {j.id: load_job(src, j) for j in exp}
    main = [j for j in exp if j.replicate == 0]
    frames = {}
    for j in main:
        p = pd.read_parquet(src / "jobs" / j.id / "preds.parquet")
        if not np.isfinite(p["score"]).all() or ((p["score"] < 0) | (p["score"] > 1)).any():
            raise RuntimeError(f"{j.id}: probabilidades inválidas")
        frames.setdefault((j.protocol, j.model), []).append(p)
    out = []
    for protocol in sorted({j.protocol for j in main}):
        ref = a1[a1["protocol"] == protocol][["scenario", "protocol", "fold", "rid", "score_B0", "score_B1"]].copy()
        ref["fold"] = ref["fold"].astype(str)
        for model in ("F1", "B4"):
            if (protocol, model) not in frames:
                continue
            p = pd.concat(frames[(protocol, model)], ignore_index=True)
            if not p["rid"].is_unique:
                raise RuntimeError(f"{protocol}/{model}: item com mais de uma predição")
            p["fold"] = p["fold"].astype(str)
            m = ref.merge(p.rename(columns={"score": f"score_{model}"}), on=["protocol", "fold", "rid"], how="left",
                          validate="one_to_one")
            if m[f"score_{model}"].isna().any():
                raise RuntimeError(f"{protocol}/{model}: {int(m[f'score_{model}'].isna().sum())} itens sem predição")
            ref = m
        out.append(ref)
    pred = pd.concat(out, ignore_index=True)
    fp = FamilyPaths(paths.root, rep=rep)
    written = [write_parquet(pred, fp.processed / "predictions" / ("e2_exploratory.parquet" if exploratory else "e2.parquet"))]
    w, hyp = evaluate_e2(fp, params, exploratory=exploratory, scenario="main")
    written += w

    # V2: arquivos de representação alinhados ao corpus
    order = corpus.index.to_numpy()
    rep_checks = {}
    for j in exp:
        d = src / "jobs" / j.id
        if (d / "rids.parquet").exists():
            r = pd.read_parquet(d / "rids.parquet")["rid"].to_numpy()
            last = np.load(d / "last.npy", mmap_mode="r")
            ok = bool(np.array_equal(r, order) and last.shape[0] == len(order) and np.isfinite(last).all())
            if (d / "layers.npy").exists():
                lay = np.load(d / "layers.npy", mmap_mode="r")
                ok = ok and lay.shape[0] == len(order) and bool(np.isfinite(lay[:, -1]).all())
            rep_checks[j.id] = ok
            if not ok:
                raise RuntimeError(f"{j.id}: representações desalinhadas ou não finitas")

    # treino
    tr_rows = []
    for jid, r in recs.items():
        best = r["attempts"][-1]["curve"]
        tr_rows.append({"job": jid, "protocol": r["job"]["protocol"], "fold": r["job"]["fold"], "model": r["job"]["model"],
                        "replicate": r["job"]["replicate"], "attempts": len(r["attempts"]), "degenerate": r["degenerate"],
                        "best_epoch": r["best_epoch"], "best_val_macro_f1": r["best_val_macro_f1"],
                        **{f"val_f1@e{c['epoch']}": c["val_macro_f1"] for c in best},
                        "train_min": r["train_seconds"] / 60, "infer_min": r["infer_seconds"] / 60,
                        "n_train": r["n_train"], "gpu": r["env"].get("gpu"), "torch": r["env"].get("torch")})
    training = pd.DataFrame(tr_rows)

    # variabilidade entre sementes (RG fold 0, detector), no mesmo conjunto de teste
    sr = params["a3"]["matrix"]["seed_replicates"]
    seed_rows = []
    for j in [x for x in exp if x.protocol == sr["protocol"] and x.fold == str(sr["fold"]) and x.model == sr["model"]]:
        p = pd.read_parquet(src / "jobs" / j.id / "preds.parquet").merge(
            corpus[["rid", "source", "label"]].reset_index(drop=True), on="rid", how="left")
        y = to_binary(p["label"].to_numpy())
        m = binary_metrics(y, p["score"].to_numpy())
        m.update(intra_source_auroc(y, p["score"].to_numpy(), p["source"].to_numpy()))
        seed_rows.append({"replicate": j.replicate, "seed": recs[j.id]["seed"], "auroc": m["auroc"], "macro_f1": m["macro_f1"],
                          "intra_auroc_weighted": m["intra_auroc_weighted"], "best_epoch": recs[j.id]["best_epoch"]})
    seeds = pd.DataFrame(seed_rows)
    sd = {k: float(seeds[k].std(ddof=1)) for k in ("auroc", "macro_f1", "intra_auroc_weighted")} if len(seeds) > 1 else {}

    res = results_root(paths, params) / ("exploratory/finetune" if exploratory else "finetune")
    written += write_table(training, res / "training")
    written += write_table(seeds, res / "seed_variability")
    summary = {"decisions": hyp["decisions"], "seed_sd": sd, "n_jobs": len(recs),
               "restarts": int((training["attempts"] > 1).sum()), "degenerate": int(training["degenerate"].sum()),
               "representation_checks_ok": all(rep_checks.values()), "gpus": sorted(set(training["gpu"].dropna())),
               "src": str(src), "jobs_sha256": {jid: r["sha256"] for jid, r in recs.items()}}
    written.append(write_json(summary, res / "integrate_summary.json"))
    (res / "integrate_report.md").write_text(
        "# A3 — importação do ajuste fino\n\n## Treino\n\n" + to_markdown(training)
        + "\n## Variabilidade entre sementes (RG fold 0, detector)\n\n" + to_markdown(seeds)
        + f"\nDP entre sementes: {sd}\n\n## Decisões (avaliador congelado)\n\n{hyp['decisions']}\n",
        encoding="utf-8", newline="\n")
    written.append(res / "integrate_report.md")
    return written, {k: v for k, v in summary.items() if k != "jobs_sha256"}


def job_dir(src: Path, protocol: str, fold: str, model: str = "F1", replicate: int = 0) -> Path:
    return src / "jobs" / f"{protocol}_{fold}_{model}_r{replicate}"

