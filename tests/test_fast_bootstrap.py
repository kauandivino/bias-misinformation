"""O bootstrap por pesos deve ser EXATAMENTE igual à reamostragem explícita."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from provbias.eval import fast_bootstrap as FB


def _data(n=500, seed=0, ties=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = np.clip(0.3 * y + rng.uniform(size=n) * 0.7, 0, 1)
    if ties:
        s = np.round(s, 2)  # força empates
    strata = np.where(rng.uniform(size=n) < 0.5, "a", "b")
    return y, s, strata


def test_weighted_metrics_equal_explicit_resampling():
    y, s, strata = _data()
    W = FB.stratified_weights(np.char.add(strata, y.astype(str)), n_boot=25, seed=1)
    for w in W:
        exp_auc = FB.explicit_resample_metric(roc_auc_score, [y, s], w)
        assert np.isclose(FB.weighted_auroc(y, s, w), exp_auc)
        exp_f1 = FB.explicit_resample_metric(
            lambda yy, ss: f1_score(yy, (ss >= 0.5).astype(int), average="macro", labels=[0, 1], zero_division=0),
            [y, s], w)
        assert np.isclose(FB.weighted_macro_f1(y, s, w), exp_f1)
    batch = FB.metric_replicates("macro_f1", y, s, W)
    assert np.allclose(batch, [FB.weighted_macro_f1(y, s, w) for w in W])


def test_weights_preserve_stratum_sizes_and_determinism():
    y, s, strata = _data()
    W1 = FB.stratified_weights(strata, n_boot=10, seed=3)
    W2 = FB.stratified_weights(strata, n_boot=10, seed=3)
    assert np.array_equal(W1, W2)
    for st in ("a", "b"):
        assert np.all(W1[:, strata == st].sum(axis=1) == (strata == st).sum())


def test_point_matches_sklearn():
    y, s, _ = _data(ties=False)
    assert np.isclose(FB.point("auroc", y, s), roc_auc_score(y, s))


def test_ci_and_paired_diff_behave():
    y, s, strata = _data(n=800, seed=5)
    noise = np.random.default_rng(9).uniform(size=y.size)
    W = FB.stratified_weights(np.char.add(strata, y.astype(str)), n_boot=300, seed=2)
    c = FB.ci("auroc", y, s, W)
    assert c["ci_low"] < c["point"] < c["ci_high"]
    d = FB.paired_diff("auroc", y, s, noise, W)
    assert d["diff"] > 0.2 and d["ci_low"] > 0 and d["p_value"] < 0.01
    r = FB.psr_ci("auroc", y, s, s, np.full(y.size, 0.5), W)
    assert np.isclose(r["point"], 1.0)
