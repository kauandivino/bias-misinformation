"""Estudo E2 — dependência do desempenho em relação à proveniência (SP2/H2–H3; pré-registro §3).

Para cada protocolo e fold: treina os baselines de proveniência (B0–B4) e o detector F1
(TF-IDF palavras 1–2 + regressão logística), avalia no teste e registra, com IC 95% por bootstrap
estratificado (fonte × rótulo; MESMAS reamostras para todos os modelos do fold -> comparações
pareadas): macro-F1, AUROC, AUROC intrafonte e PSR (b_prov ∈ {B1, B2, B4}).

Cenários: ``main`` (corpus auditado) e as análises de sensibilidade pré-registradas S1–S5, que
rodam um subconjunto de modelos/protocolos (``params.e2.sensitivity``).
As predições por item (data/processed/predictions/) alimentam os testes de hipótese agregados
(``provbias.experiments.hypotheses``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from provbias.eval import fast_bootstrap as FB
from provbias.eval.metrics import binary_metrics, intra_source_auroc, to_binary
from provbias.experiments.common import e2_out_dir, iter_folds, load_inputs
from provbias.models.baselines import (
    InferredSourcePrior,
    Majority,
    PermutedWithinSource,
    SourcePrior,
    SurfaceOnly,
)
from provbias.models.linear import TfidfLogReg
from provbias.paths import Paths
from provbias.text.features import surface_frame
from provbias.utils.io import write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "protocols": ["R", "RG", "LODO", "LOPO", "WP", "IF", "T"],
    "models": ["B0", "B1", "B2", "B3", "B4", "F1"],
    "n_boot": 1000, "features": "word12", "c_grid": [0.25, 1.0, 4.0],
    "provenance_baselines": ["B1", "B2", "B4"],
    "sensitivity": {"protocols": ["RG", "LODO"], "models": ["B0", "B1", "B4", "F1"]},
}

SCENARIOS = {
    "main": "corpus auditado",
    "S1": "sem itens pt-PT",
    "S2": "sem LLM4BR-300",
    "S3": "rótulos alternativos (label_alt) onde houver",
    "S4": "sem duplicatas entre fontes",
    "S5": "Fake.br com texto completo (text_alt)",
}


def apply_scenario(corpus: pd.DataFrame, scenario: str) -> pd.DataFrame:
    c = corpus.copy()
    if scenario == "main":
        return c
    if scenario == "S1":
        return c[c["language_variety"] != "pt-PT"]
    if scenario == "S2":
        return c[c["source"] != "llm4br300"]
    if scenario == "S3":
        alt = c["label_alt"].where(c["label_alt"].isin(["fake", "true"]))
        return c.assign(label=alt.fillna(c["label"]))
    if scenario == "S4":
        return c[~c["flag_cross_source_dup"]]
    if scenario == "S5":
        m = (c["source"] == "fakebr") & c["text_alt"].notna()
        return c.assign(text=c["text"].where(~m, c["text_alt"]))
    raise ValueError(f"cenário desconhecido: {scenario}")


def _models(names: list[str], seed: int, cfg: dict, surface_cache: pd.DataFrame) -> dict:
    grid = tuple(cfg["c_grid"])
    factory = {
        "B0": lambda: Majority(),
        "B1": lambda: SourcePrior(),
        "B2": lambda: InferredSourcePrior(features=cfg["features"], seed=seed),
        "B3": lambda: SurfaceOnly(seed=seed, cache=surface_cache),
        "B4": lambda: PermutedWithinSource(features=cfg["features"], seed=seed),
        "F1": lambda: TfidfLogReg(features=cfg["features"], seed=seed, c_grid=grid),
    }
    return {n: factory[n]() for n in names}


def run_e2(paths: Paths, params: dict[str, Any], exploratory: bool = False,
           scenario: str = "main") -> tuple[list, dict]:
    cfg = {**DEFAULTS, **params.get("e2", {})}
    master = int(params["seed"])
    corpus, splits = load_inputs(paths)
    corpus = apply_scenario(corpus, scenario)
    if scenario == "main":
        protocols, model_names = cfg["protocols"], cfg["models"]
    else:
        protocols, model_names = cfg["sensitivity"]["protocols"], cfg["sensitivity"]["models"]
    out = e2_out_dir(paths, exploratory, scenario)
    prov_baselines = [b for b in cfg["provenance_baselines"] if b in model_names]
    surface_cache = surface_frame(corpus["text"]).set_axis(corpus["rid"].to_numpy()) if "B3" in model_names else None
    metric_rows, psr_rows, pred_frames = [], [], []
    for protocol in protocols:
        for fold, tr, va, te in iter_folds(corpus, splits, protocol):
            if te.empty or tr["label"].nunique() < 2:
                log.warning("E2 %s/%s/%s: fold vazio ou com uma classe — pulado", scenario, protocol, fold)
                continue
            seed = derive_seed(master, "e2", scenario, protocol, fold)
            y = to_binary(te["label"].to_numpy())
            W = FB.stratified_weights((te["source"] + "|" + te["label"]).to_numpy(), int(cfg["n_boot"]), seed)
            scores = {}
            for name, model in _models(model_names, seed, cfg, surface_cache).items():
                model.fit(tr, va)
                scores[name] = np.asarray(model.predict_proba(te), dtype=float)
            pred_frames.append(pd.DataFrame({"scenario": scenario, "protocol": protocol, "fold": fold,
                                             "rid": te["rid"].to_numpy(),
                                             **{f"score_{k}": v for k, v in scores.items()}}))
            for name, s in scores.items():
                m = binary_metrics(y, s)
                m.update(intra_source_auroc(y, s, te["source"].to_numpy()))
                for metric in ("macro_f1", "auroc"):
                    c = FB.ci(metric, y, s, W)
                    m[f"{metric}_ci_low"], m[f"{metric}_ci_high"] = c["ci_low"], c["ci_high"]
                metric_rows.append({"scenario": scenario, "protocol": protocol, "fold": fold, "model": name, **m})
            if "F1" in scores and "B0" in scores:
                for prov in prov_baselines:
                    for metric in ("macro_f1", "auroc"):
                        r = FB.psr_ci(metric, y, scores["F1"], scores[prov], scores["B0"], W)
                        psr_rows.append({"scenario": scenario, "protocol": protocol, "fold": fold, "b_prov": prov,
                                         "metric": metric, "psr": r["point"], "ci_low": r["ci_low"],
                                         "ci_high": r["ci_high"]})
            f1m = metric_rows[-1] if metric_rows else {}
            log.info("E2 %s/%s/%s: F1 macro-F1=%.3f AUROC=%.3f (n=%d)", scenario, protocol, fold,
                     f1m.get("macro_f1", np.nan), f1m.get("auroc", np.nan), len(te))
    metrics = pd.DataFrame(metric_rows)
    psr_df = pd.DataFrame(psr_rows)
    keys = ["macro_f1", "auroc", "balanced_accuracy", "intra_auroc_weighted", "ece"]
    agg = metrics.groupby(["protocol", "model"])[keys].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    written = []
    written += write_table(metrics, out / "e2_metrics_by_fold")
    written += write_table(agg, out / "e2_metrics_summary")
    if not psr_df.empty:
        psr_agg = psr_df.groupby(["protocol", "b_prov", "metric"])["psr"].agg(["mean", "std", "min", "max"]).reset_index()
        written += write_table(psr_df, out / "e2_psr_by_fold")
        written += write_table(psr_agg, out / "e2_psr_summary")
    suffix = ("_exploratory" if exploratory else "") + ("" if scenario == "main" else f"_{scenario}")
    pred_path = paths.processed / "predictions" / f"e2{suffix}.parquet"
    written.append(write_parquet(pd.concat(pred_frames, ignore_index=True), pred_path))
    mode = "exploratory" if exploratory else "confirmatory"
    return written, {"mode": mode, "scenario": scenario, "n_folds": int(metrics[["protocol", "fold"]].drop_duplicates().shape[0])}
