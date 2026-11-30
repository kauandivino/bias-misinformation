"""Smoke test ponta a ponta de E1/E2 + avaliação de hipóteses num projeto sintético (modo exploratório)."""

import json

import numpy as np
import pandas as pd

from provbias.experiments.e1_identifiability import run_e1
from provbias.experiments.e2_dependence import run_e2
from provbias.experiments.hypotheses import INC, REF, SUP, decide, evaluate_e1, evaluate_e2
from provbias.paths import Paths
from provbias.splits.build import build_splits


def _project(tmp_path):
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(200)]
    rows = []
    for s, prior in (("s1", 0.8), ("s2", 0.5), ("s3", 0.3)):
        for i in range(150):
            lab = "fake" if rng.uniform() < prior else "true"
            words = list(rng.choice(vocab, 20)) + [f"marca_{s}", "mentira" if lab == "fake" else "fato"]
            rows.append({"rid": f"{s}:{i}", "source": s, "label": lab, "text": " ".join(words),
                         "keep": True, "cluster_id": f"{s}:{i}", "date": f"2020-01-{1 + i % 28:02d}",
                         "language_variety": "pt-PT" if (s == "s1" and i % 3 == 0) else "pt-BR",
                         "label_alt": None, "flag_cross_source_dup": False, "text_alt": None})
    corpus = pd.DataFrame(rows)
    params = {
        "seed": 7,
        "splits": {"n_folds": 3, "val_fraction": 0.2, "min_per_class_intrasource": 10,
                   "platform_groups": {"g1": ["s1"], "g2": ["s2", "s3"]}, "lopo_always_train": [],
                   "within_platform_pairs": [["s2", "s3"]],
                   "temporal": {"sources": ["s1"], "test_quantile": 0.7, "min_date_coverage": 0.8}},
        "e1": {"features": "word12", "class_map": {"s2": "s23", "s3": "s23"},
               "tasks": [{"task": "prov5", "variant": "all", "levels": ["L0", "L4"]},
                         {"task": "prov5", "variant": "fake_only", "levels": ["L4"]},
                         {"task": "prov5", "variant": "true_only", "levels": ["L4"]},
                         {"task": "pair:s2|s3", "variant": "all", "levels": ["L4"]}]},
        "e2": {"protocols": ["R", "RG", "LODO", "WP"], "n_boot": 50,
               "sensitivity": {"protocols": ["RG", "LODO"], "models": ["B0", "B1", "B4", "F1"]}},
        "hypotheses": {
            "n_boot": 50,
            "h1a": {"task": "prov5", "variant": "all", "level": "L4", "support": 0.8, "refute": 0.5},
            "h1b": {"task": "prov5", "variants": ["fake_only", "true_only"], "level": "L4", "support": 0.8, "refute": 0.5},
            "h1c": {"task": "pair:s2|s3", "variant": "all", "level": "L4", "support": 0.75, "refute": 0.6},
            "h1d": {"task": "pair:s2|s3", "variant": "all", "level": "L4"},
            "h1e": {"task": "prov5", "variant": "all", "level": "L0", "support": 0.6, "refute": 0.4},
            "h2": {"b_prov": "B4", "metric": "auroc", "support": 0.5, "support_ci_low": 0.35, "refute": 0.2},
            "h3a": {"metric": "macro_f1", "support": 0.15, "refute": 0.05, "min_per_class": 10},
            "h3b": {"alpha": 0.05, "min_per_class": 10},
        },
    }
    paths = Paths(tmp_path)
    paths.processed.mkdir(parents=True)
    corpus.to_parquet(paths.corpus, index=False)
    splits, _ = build_splits(corpus[["rid", "source", "label", "cluster_id", "date"]], params)
    splits.to_parquet(paths.splits, index=False)
    return paths, params


def test_decide():
    assert decide(0.9, 0.8, 0.5) == SUP
    assert decide(0.6, 0.8, 0.5) == INC
    assert decide(0.4, 0.8, 0.5) == REF


def test_e1_e2_and_hypotheses_end_to_end(tmp_path):
    paths, params = _project(tmp_path)
    exp = paths.results / "e1" / "exploratory"

    run_e1(paths, params, exploratory=True)
    summary = pd.read_csv(exp / "e1_summary.csv")
    top = summary[(summary.task == "prov5") & (summary.variant == "all") & (summary.level == "L0")]
    assert top["macro_f1_mean"].iloc[0] > 0.9   # marcas de fonte no texto
    _, h1 = evaluate_e1(paths, params, exploratory=True)
    assert set(h1["decisions"]) == {"H1A", "H1B", "H1C", "H1D", "H1E"}

    run_e2(paths, params, exploratory=True)
    metrics = pd.read_csv(paths.results / "e2" / "exploratory" / "main" / "e2_metrics_by_fold.csv")
    assert set(metrics["model"]) == {"B0", "B1", "B2", "B3", "B4", "F1"}
    _, h2 = evaluate_e2(paths, params, exploratory=True)
    assert set(h2["decisions"]) == {"H2", "H3A", "H3B", "H3C"}
    rep = json.loads((paths.results / "e2" / "exploratory" / "main" / "hypotheses_e2.json").read_text(encoding="utf-8"))
    assert rep["scenario"] == "main"

    run_e2(paths, params, exploratory=True, scenario="S1")
    _, hs = evaluate_e2(paths, params, exploratory=True, scenario="S1")
    assert "H2" in hs["decisions"]
    assert (paths.processed / "predictions" / "e2_exploratory_S1.parquet").exists()
