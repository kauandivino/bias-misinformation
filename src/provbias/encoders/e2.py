"""E2 na família de embeddings congelados (adendo A1): dependência do desempenho em relação à proveniência.

Espelha ``provbias.experiments.e2_dependence.run_e2`` trocando só a representação do detector e dos
baselines que dependem do texto (B2, B4). Para cada protocolo e fold, a MESMA semente do E2 original
(``derive_seed(master, "e2", cenário, protocolo, fold)``) dá:
- as mesmas reamostras de bootstrap (comparações pareadas entre representações);
- a mesma permutação intrafonte no B4;
- os mesmos B0, B1 e B3 (independentes da representação; servem de verificação de consistência).
Na família, ``F1`` continua sendo o nome do detector LINEAR (família F1 do pré-projeto); o que muda é a
representação de entrada (embeddings congelados de ``a1.representation`` no nível ``a1.e2.level``).
Cenários: ``main`` e as sensibilidades pré-registradas no A1 (S1–S4; S5 excluído, ver o adendo).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from provbias.encoders.common import FamilyPaths
from provbias.encoders.embed import EmbeddingStore
from provbias.encoders.models import EmbInferredSourcePrior, EmbLinear, EmbPermutedWithinSource
from provbias.eval import fast_bootstrap as FB
from provbias.eval.metrics import binary_metrics, intra_source_auroc, to_binary
from provbias.experiments.common import e2_out_dir, iter_folds, load_inputs
from provbias.experiments.e2_dependence import apply_scenario
from provbias.models.baselines import Majority, SourcePrior, SurfaceOnly
from provbias.paths import Paths
from provbias.text.features import surface_frame
from provbias.utils.io import write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


def _models(names: list[str], seed: int, cfg: dict, store: EmbeddingStore, surface_cache: pd.DataFrame) -> dict:
    grid, level = tuple(cfg["c_grid"]), cfg["level"]
    factory = {
        "B0": lambda: Majority(),
        "B1": lambda: SourcePrior(),
        "B2": lambda: EmbInferredSourcePrior(store=store, level=level, c_grid=grid, seed=seed),
        "B3": lambda: SurfaceOnly(seed=seed, cache=surface_cache),
        "B4": lambda: EmbPermutedWithinSource(store=store, level=level, c_grid=grid, seed=seed),
        "F1": lambda: EmbLinear(store=store, level=level, c_grid=grid, seed=seed),
    }
    return {n: factory[n]() for n in names}


def run_e2_family(paths: Paths, params: dict[str, Any], exploratory: bool = False,
                  scenario: str = "main") -> tuple[list, dict]:
    a1 = params["a1"]
    rep, cfg = a1["representation"], a1["e2"]
    if scenario != "main" and scenario not in cfg["scenarios"]:
        raise ValueError(f"cenário {scenario} não pré-registrado no A1 (permitidos: {cfg['scenarios']})")
    master = int(params["seed"])
    fp = FamilyPaths(paths.root, rep=rep)
    store = EmbeddingStore(paths, rep)
    corpus, splits = load_inputs(paths)
    corpus = apply_scenario(corpus, scenario)
    missing = ~corpus.index.isin(store.available(cfg["level"]))
    if missing.any():
        raise RuntimeError(f"{int(missing.sum())} itens sem embedding no nível {cfg['level']}")
    if scenario == "main":
        protocols, model_names = cfg["protocols"], cfg["models"]
    else:
        protocols, model_names = cfg["sensitivity"]["protocols"], cfg["sensitivity"]["models"]
    out = e2_out_dir(fp, exploratory, scenario)
    prov_baselines = [b for b in cfg["provenance_baselines"] if b in model_names]
    surface_cache = surface_frame(corpus["text"]).set_axis(corpus["rid"].to_numpy()) if "B3" in model_names else None
    metric_rows, psr_rows, pred_frames, fit_rows = [], [], [], []
    for protocol in protocols:
        for fold, tr, va, te in iter_folds(corpus, splits, protocol):
            if te.empty or tr["label"].nunique() < 2:
                log.warning("E2[%s] %s/%s/%s: fold vazio ou com uma classe — pulado", rep, scenario, protocol, fold)
                continue
            seed = derive_seed(master, "e2", scenario, protocol, fold)
            y = to_binary(te["label"].to_numpy())
            W = FB.stratified_weights((te["source"] + "|" + te["label"]).to_numpy(), int(cfg["n_boot"]), seed)
            scores = {}
            for name, model in _models(model_names, seed, cfg, store, surface_cache).items():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(tr, va)
                inner = getattr(model, "model_", None) or getattr(model, "src_clf_", None) or model
                fit_rows.append({"scenario": scenario, "protocol": protocol, "fold": fold, "model": name,
                                 "C": getattr(inner, "selected_c", None),
                                 "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning)
                                                             for w in caught)})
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
            log.info("E2[%s] %s/%s/%s: F1 macro-F1=%.3f AUROC=%.3f (n=%d)", rep, scenario, protocol, fold,
                     f1m.get("macro_f1", np.nan), f1m.get("auroc", np.nan), len(te))
    metrics = pd.DataFrame(metric_rows)
    psr_df = pd.DataFrame(psr_rows)
    keys = ["macro_f1", "auroc", "balanced_accuracy", "intra_auroc_weighted", "ece"]
    agg = metrics.groupby(["protocol", "model"])[keys].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    fits = pd.DataFrame(fit_rows)
    written = []
    written += write_table(metrics, out / "e2_metrics_by_fold")
    written += write_table(agg, out / "e2_metrics_summary")
    written += write_table(fits, out / "e2_model_selection")
    if not psr_df.empty:
        psr_agg = psr_df.groupby(["protocol", "b_prov", "metric"])["psr"].agg(["mean", "std", "min", "max"]).reset_index()
        written += write_table(psr_df, out / "e2_psr_by_fold")
        written += write_table(psr_agg, out / "e2_psr_summary")
    suffix = ("_exploratory" if exploratory else "") + ("" if scenario == "main" else f"_{scenario}")
    pred_path = fp.processed / "predictions" / f"e2{suffix}.parquet"
    written.append(write_parquet(pd.concat(pred_frames, ignore_index=True), pred_path))
    mode = "exploratory" if exploratory else "confirmatory"
    return written, {"mode": mode, "representation": rep, "scenario": scenario,
                     "n_folds": int(metrics[["protocol", "fold"]].drop_duplicates().shape[0]),
                     "convergence_warnings": int(fits["convergence_warnings"].sum())}
