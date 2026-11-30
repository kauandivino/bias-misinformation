import math

import numpy as np
import pytest

from provbias.eval import metrics as M
from provbias.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from provbias.eval.permutation import permute_within
from provbias.eval.stats import holm, mcnemar


def test_to_binary():
    assert M.to_binary(["fake", "true", "fake"]).tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        M.to_binary(["fake", "x"])


def test_binary_metrics_perfect_and_constant():
    y = np.array([1, 1, 0, 0])
    perfect = M.binary_metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert perfect["macro_f1"] == 1.0 and perfect["auroc"] == 1.0
    const = M.binary_metrics(y, np.full(4, 0.7))
    assert const["auroc"] == 0.5
    assert math.isclose(const["macro_f1"], (2 / 3 + 0) / 2)  # tudo "fake"


def test_auroc_nan_with_one_class():
    assert math.isnan(M.auroc(np.array([1, 1]), np.array([0.2, 0.3])))


def test_intra_source_auroc_removes_between_source_ordering():
    # Fonte A: tudo fake e escore alto; fonte B: tudo true e escore baixo -> AUROC global = 1,
    # mas nenhuma fonte tem as duas classes -> AUROC intrafonte indefinido.
    y = np.array([1] * 20 + [0] * 20)
    s = np.array([0.9] * 20 + [0.1] * 20)
    src = np.array(["A"] * 20 + ["B"] * 20)
    assert M.auroc(y, s) == 1.0
    assert math.isnan(M.intra_source_auroc(y, s, src)["intra_auroc_weighted"])


def test_psr_definition():
    assert M.psr(0.9, 0.9, 0.5) == 1.0
    assert M.psr(0.9, 0.5, 0.5) == 0.0
    assert math.isclose(M.psr(0.9, 0.7, 0.5), 0.5)
    assert math.isnan(M.psr(0.5, 0.6, 0.5))  # detector não supera o trivial


def test_ece_calibrated_vs_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert M.expected_calibration_error(y, p) < 0.02
    assert M.expected_calibration_error(y, np.where(p > 0.5, 1.0, 0.0)) > 0.2


def test_permute_within_preserves_stratum_counts():
    rng = np.random.default_rng(1)
    labels = np.array(["fake"] * 30 + ["true"] * 10 + ["fake"] * 5 + ["true"] * 25)
    strata = np.array(["A"] * 40 + ["B"] * 30)
    perm = permute_within(labels, strata, rng)
    for s in ("A", "B"):
        assert sorted(perm[strata == s]) == sorted(labels[strata == s])
    assert (perm != labels).any()


def test_bootstrap_ci_contains_point_and_is_deterministic():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    s = np.clip(y * 0.3 + rng.uniform(size=400) * 0.7, 0, 1)
    strata = np.where(y == 1, "f", "t")
    a = bootstrap_ci(M.auroc, y, s, strata, n_boot=200, seed=3)
    b = bootstrap_ci(M.auroc, y, s, strata, n_boot=200, seed=3)
    assert a == b
    assert a["ci_low"] <= a["point"] <= a["ci_high"]


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 600)
    good = np.clip(y * 0.6 + rng.uniform(size=600) * 0.4, 0, 1)
    bad = rng.uniform(size=600)
    r = paired_bootstrap_diff(M.auroc, y, good, bad, np.where(y == 1, "f", "t"), n_boot=300, seed=5)
    assert r["diff"] > 0.3 and r["ci_low"] > 0 and r["p_value"] < 0.01


def test_holm_and_mcnemar():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    y = np.array([1] * 50)
    a = np.array([1] * 50)
    b = np.array([1] * 20 + [0] * 30)
    r = mcnemar(y, a, b)
    assert r["n01"] == 30 and r["p_value"] < 1e-5
