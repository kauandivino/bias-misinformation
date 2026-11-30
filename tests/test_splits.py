"""Invariantes e determinismo dos splits num corpus sintético com duplicatas entre fontes."""

import numpy as np
import pandas as pd
import pytest

from provbias.splits.build import build_splits
from provbias.splits.checks import SplitInvariantError, check_splits, leakage_report

PARAMS = {
    "seed": 123,
    "splits": {
        "n_folds": 5, "val_fraction": 0.1, "min_per_class_intrasource": 20,
        "platform_groups": {"g1": ["s1"], "g2": ["s2", "s3"]},
        "lopo_always_train": [],
        "within_platform_pairs": [["s2", "s3"], ["s3", "s2"]],
        "temporal": {"sources": ["s1"], "test_quantile": 0.7, "min_date_coverage": 0.8},
    },
}


def _corpus(n_per_source: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    cid = 0
    for s in ("s1", "s2", "s3"):
        for i in range(n_per_source):
            rows.append({"rid": f"{s}:{i}", "source": s, "label": "fake" if rng.uniform() < 0.4 else "true",
                         "cluster_id": f"c{cid}", "date": f"2020-01-{1 + i % 28:02d}"})
            cid += 1
    df = pd.DataFrame(rows)
    # clusters compartilhados entre fontes e dentro da fonte (quase-duplicatas)
    df.loc[df["rid"].isin(["s2:0", "s3:0", "s3:1"]), "cluster_id"] = "shared1"
    df.loc[df["rid"].isin(["s1:5", "s1:6", "s1:7"]), "cluster_id"] = "shared2"
    return df


def test_invariants_hold_and_naive_split_leaks():
    df = _corpus()
    splits, purged = build_splits(df, PARAMS)
    check_splits(splits, df, PARAMS)  # não deve levantar
    leak = leakage_report(splits, df)
    assert (leak.loc[leak["protocol"] != "R", "test_items_with_cluster_in_train"] == 0).all()
    assert purged.loc[purged["protocol"] == "LODO", "purged_from_train_pool"].sum() > 0


def test_determinism():
    df = _corpus()
    a, _ = build_splits(df, PARAMS)
    b, _ = build_splits(df, PARAMS)
    pd.testing.assert_frame_equal(a, b)


def test_check_detects_leak():
    df = _corpus()
    splits, _ = build_splits(df, PARAMS)
    # forja vazamento: põe no treino de RG/0 um item do mesmo cluster de um item de teste
    test_rid = splits[(splits.protocol == "RG") & (splits.fold == "0") & (splits.part == "test")].rid.iloc[0]
    cl = df.loc[df.rid == test_rid, "cluster_id"].iloc[0]
    df2 = df.copy()
    other = splits[(splits.protocol == "RG") & (splits.fold == "0") & (splits.part == "train")].rid.iloc[0]
    df2.loc[df2.rid == other, "cluster_id"] = cl
    with pytest.raises(SplitInvariantError):
        check_splits(splits, df2, PARAMS)
