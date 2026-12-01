"""Adendo A2 (Estudo 4, encoder congelado): componentes contra referências independentes e o
pipeline de ponta a ponta num projeto sintético (modo exploratório)."""

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score

from provbias.e4 import boot
from provbias.e4.common import artifacts, require_frozen_a2
from provbias.e4.erasure import cross_cov, fit_leace, fit_random, max_within_class_cross_cov, onehot
from provbias.e4.ridge import RidgePath, alpha_grid, balanced_weights, fit_select
from provbias.e4.tension import confusion_costs
from provbias.experiments.gate import PreregistrationError
from provbias.utils.hashing import sha256_file


# ------------------------------------------------------------------------------ ridge
def test_ridge_path_matches_sklearn_weighted_ridge():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 12))
    y = (X[:, 0] + rng.normal(size=300) > 0.5).astype(int)
    w = balanced_weights(y)
    rp = RidgePath(X, y.astype(float), w)
    for a in (0.1, 10.0, 1000.0):
        ref = Ridge(alpha=a).fit(X, y, sample_weight=w)
        np.testing.assert_allclose(rp.coef(a)[:, 0], ref.coef_, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(rp.predict_path(X, [a])[0][:, 0], ref.predict(X), rtol=1e-6, atol=1e-9)
    assert np.isclose(w[y == 1].sum(), w[y == 0].sum())


def test_fit_select_classify_recovers_signal_and_reports_edges():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 8))
    y = np.array(["a", "b", "c"])[np.argmax(X[:, :3], axis=1)]
    r = fit_select(X[:400], y[:400], X[400:500], y[400:500], X[500:], "classify", alpha_grid(-3, 1, 1))
    assert f1_score(y[500:], r["pred"], average="macro") > 0.8
    assert len(r["val_scores"]) == 5 and isinstance(r["edge"], bool)


# ------------------------------------------------------------------------------ bootstrap
def test_macro_f1_replicates_equal_explicit_resampling():
    rng = np.random.default_rng(2)
    t = rng.choice(["a", "b", "c"], 200)
    p = np.where(rng.uniform(size=200) < 0.7, t, rng.choice(["a", "b", "c"], 200))
    W = rng.integers(0, 3, size=(5, 200)).astype(float)
    reps = boot.macro_f1_replicates(t, p, ["a", "b", "c"], W)
    for b in range(5):
        ti, pi = np.repeat(t, W[b].astype(int)), np.repeat(p, W[b].astype(int))
        assert np.isclose(reps[b], f1_score(ti, pi, average="macro", labels=["a", "b", "c"], zero_division=0))


def test_auc_decomposition_identity_and_constant_within_source():
    rng = np.random.default_rng(3)
    g = rng.choice(["s1", "s2", "s3"], 400)
    prior = pd.Series({"s1": 0.8, "s2": 0.5, "s3": 0.2})
    y = (rng.uniform(size=400) < prior[g].to_numpy()).astype(int)
    s = y * 0.5 + rng.normal(size=400) + prior[g].to_numpy()
    d = boot.AucDecomposition(y, s, g)
    pt = d.point()
    assert np.isclose(pt["auroc"], roc_auc_score(y, s))
    assert np.isclose(pt["w_within"] * pt["auc_within"] + (1 - pt["w_within"]) * pt["auc_between"], pt["auroc"])
    within = [roc_auc_score(y[g == k], s[g == k]) for k in ("s1", "s2", "s3")]
    wts = [(y[g == k].sum()) * ((1 - y[g == k]).sum()) for k in ("s1", "s2", "s3")]
    assert np.isclose(pt["auc_within"], np.average(within, weights=wts))
    b1 = boot.AucDecomposition(y, prior[g].to_numpy(), g).point()  # escore constante dentro da fonte (B1)
    assert b1["auc_within"] == 0.5 and b1["auc_between"] > 0.5
    w = rng.integers(0, 3, 400).astype(float)  # pesos inteiros = reamostra explícita
    rep = d.evaluate(w)
    yi, si = np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int))
    assert np.isclose(rep["auroc"], roc_auc_score(yi, si))


# ------------------------------------------------------------------------------ apagamento
def _erasure_data(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    src = rng.choice(3, n)
    prior = np.array([0.85, 0.5, 0.2])[src]
    y = (rng.uniform(size=n) < prior).astype(int)
    X = rng.normal(size=(n, 20))
    X[:, 0] += 2.0 * (src == 0) - 1.5 * (src == 2)       # fonte
    X[:, 1] += 1.5 * y                                     # veracidade (dentro de cada fonte)
    X[:, 2] += 1.0 * (src == 1) + 0.8 * y                  # misto
    return X, src, y


def test_conditional_leace_guards_source_within_class_and_keeps_veracity():
    X, src, y = _erasure_data()
    S = onehot(src, [0, 1, 2])
    er = fit_leace(X, S, y)
    Xe = er.transform(X)
    assert er.rank <= 2 * (3 - 1)
    assert max_within_class_cross_cov(Xe, S, y) < 1e-10 * max(1.0, max_within_class_cross_cov(X, S, y))
    for c in (0, 1):  # dentro de cada classe, nenhuma sonda linear separa as fontes melhor que o acaso
        m = y == c
        clf = LogisticRegression(max_iter=2000).fit(Xe[m], src[m])
        assert f1_score(src[m], clf.predict(Xe[m]), average="macro") < 0.45
    det = LogisticRegression(max_iter=2000).fit(Xe, y)
    assert roc_auc_score(y, det.decision_function(Xe)) > 0.8     # a veracidade sobrevive
    # entre fontes, o escore só varia pelo rótulo: a parte "entre" do AUROC encolhe
    orig = LogisticRegression(max_iter=2000).fit(X, y)
    d0 = boot.AucDecomposition(y, orig.decision_function(X), src).point()
    d1 = boot.AucDecomposition(y, det.decision_function(Xe), src).point()
    assert d1["auc_between"] < d0["auc_between"]


def test_marginal_leace_and_random_control():
    X, src, y = _erasure_data(seed=5)
    S = onehot(src, [0, 1, 2])
    er = fit_leace(X, S)
    assert np.abs(cross_cov(er.transform(X), S)).max() < 1e-10
    rnd = fit_random(X, 4, np.random.default_rng(0))
    assert rnd.rank == 4
    Xr = rnd.transform(X)
    assert np.linalg.matrix_rank(Xr - Xr.mean(0)) == X.shape[1] - 4


# ------------------------------------------------------------------------------ T1
def test_confusion_costs():
    pi = np.array([0.9, 0.5, 0.5])
    cm = np.array([[90, 10, 0], [0, 80, 20], [0, 0, 100]])
    c = confusion_costs(cm, pi)
    assert np.isclose(c["bal_error"], (0.1 + 0.2 + 0.0) / 3)
    assert np.isclose(c["bal_cost"], (0.1 * 0.4 + 0.0) / 3)   # trocar 2 ↔ 3 (mesmo π) não custa nada
    assert np.isclose(c["kappa"], c["bal_cost"] / c["bal_error"])


# ------------------------------------------------------------------------------ ponta a ponta
@pytest.fixture
def project(tmp_path):
    from test_encoders_a1 import _a1_params, _embeddings
    from test_experiments_smoke import _project

    paths, params = _project(tmp_path)
    _embeddings(paths, levels=("L0", "L4", "L5"))
    d = paths.processed / "embeddings" / "toy"
    idx = pd.read_parquet(d / "L0_index.parquet")
    idx.loc[idx.index[:20], "truncated"] = True
    idx.to_parquet(d / "L0_index.parquet", index=False)
    params = _a1_params(params)
    params["a2"] = {
        "representation": "toy", "n_boot": 30,
        "probe": {"levels": {"L0": ["src6", "prov5", "genre3", "pair", "control", "veracity", "b4r", "b2r"],
                             "L4": ["src6", "prov5", "genre3", "pair", "control"]},
                  "alpha_exponents": {"start": -3.0, "stop": 1.0, "step": 1.0},
                  "class_map": {"s2": "s23", "s3": "s23"}, "genre_groups": {"g1": ["s1"], "g2": ["s2", "s3"]},
                  "pair": ["s2", "s3"]},
        "erasure": {"level": "L0", "protocols": ["RG", "LODO"], "c_grid": [0.1, 1.0], "n_random": 2,
                    "residual_protocols": ["RG"], "mlp": {"hidden": 8, "max_iter": 30}, "mlp_variants": ["orig", "cond"],
                    "n_jobs": 1},
        "tension": {"t1_levels": ["L0", "L4"], "t2_models": ["F1", "B1", "B2", "B4"]},
        "cgrid": {"c_grid": [0.01, 0.1, 1.0],
                  "e1_tasks": [{"task": "prov5", "variant": "all", "levels": ["L4"]},
                               {"task": "pair:s2|s3", "variant": "all", "levels": ["L4"]}],
                  "e2_protocols": ["RG", "LODO"], "e2_models": ["F1", "B2", "B4"], "n_jobs": 1},
        "criteria": {"h5a_support": 0.3, "h5a_refute": 0.05, "control_max_macro_f1": 0.6, "h5b_delta": 0.02},
    }
    return paths, params


def test_a2_end_to_end(project):
    paths, params = project
    from provbias.e4.cgrid import run_cgrid
    from provbias.e4.erasure import run_erasure
    from provbias.e4.probes import run_probes
    from provbias.e4.report import run_report
    from provbias.e4.tension import run_tension
    from provbias.encoders.common import FamilyPaths
    from provbias.encoders.e1 import run_e1_family
    from provbias.encoders.e2 import run_e2_family
    from provbias.experiments.e1_identifiability import run_e1
    from provbias.experiments.e2_dependence import run_e2
    from provbias.experiments.hypotheses import evaluate_e1, evaluate_e2

    fp = FamilyPaths(paths.root, rep="toy")
    run_e1(paths, params)
    evaluate_e1(paths, params)
    run_e2(paths, params)
    run_e1_family(paths, params)
    evaluate_e1(fp, params)
    run_e2_family(paths, params)
    evaluate_e2(fp, params)

    _, n = run_probes(paths, params, exploratory=True)
    out = paths.results / "encoders" / "toy" / "a2" / "exploratory"
    m = pd.read_csv(out / "probe" / "probe_metrics.csv")
    assert set(m["layer"]) == {0, 1}
    src = m[(m.level == "L0") & (m.task == "src6")]["point"]
    ctrl = m[(m.level == "L0") & (m.task == "control")]["point"]
    assert src.min() > 0.9 and ctrl.max() < 0.6          # marca de fonte forte; controle perto do acaso
    assert n["selectivity"]["L0"]["max_selectivity"] > 0.3

    _, nt = run_tension(paths, params, exploratory=True)
    assert nt["checks"]["B1_within_minus_half"] < 0.05   # B1 é constante por fonte DENTRO de cada fold
    assert max(v for k, v in nt["checks"].items() if k.endswith("identity")) < 1e-9
    assert (out / "tension" / "trunc_emb" / "e2" / "main" / "hypotheses_e2.csv").exists()

    _, ne = run_erasure(paths, params, exploratory=True)
    assert ne["v1_orig_vs_a1_max_abs_diff"] < 1e-12         # detector original = A1
    assert ne["max_within_cov_after_cond"] < 1e-6
    assert {"cond:macro_f1", "rand:macro_f1", "marg:macro_f1"} <= set(ne["h5b"])

    _, nc = run_cgrid(paths, params, exploratory=True)
    assert nc["e1"]["v3_max_abs_diff_same_c"] == 0.0         # mesmo C -> mesmo resultado do A1
    assert nc["e2"]["v3_max_abs_diff_same_c"] < 1e-12
    assert set(nc["e2"]["decisions"]) >= {"H2", "H3A"}

    from provbias.encoders.compare import run_compare

    run_compare(paths, params)
    _, nr = run_report(paths, params, exploratory=True)
    assert set(nr["decisions"]) == {"H5a·C", "H5b·C", "H5·C"}
    assert set(nr["readings"]) == {"P1", "P2", "P3"}


def test_a2_gate(project):
    paths, params = project
    (paths.root / "projeto").mkdir()
    # artefatos que o projeto sintético não tem: cria vazios para o teste do portão
    for p in artifacts(paths, "toy").values():
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
    pr = {"status": "draft", "studies": ["a2-probe"], "corpus_sha256": sha256_file(paths.corpus),
          "splits_sha256": sha256_file(paths.splits),
          "artifacts_sha256": {k: sha256_file(v) for k, v in artifacts(paths, "toy").items()}}
    f = paths.root / "projeto" / "preregistro_A2.yaml"
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a2(paths, "toy", "a2-probe")
    pr["status"] = "frozen"
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_a2(paths, "toy", "a2-probe") == "confirmatory"
    with pytest.raises(PreregistrationError):
        require_frozen_a2(paths, "toy", "a2-erasure")
    lay = paths.processed / "embeddings" / "toy" / "L0_layers.npy"
    a = np.load(lay)
    a[0, 0, 0] += 1
    np.save(lay, a)                                     # médias por camada alteradas após o congelamento
    with pytest.raises(PreregistrationError):
        require_frozen_a2(paths, "toy", "a2-probe")
