"""Testes do adendo A7 (detector mitigado e rótulos locais juntos). Só dados sintéticos."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from provbias.a6 import control as C6
from provbias.a6.common import load_sources
from provbias.a6.engine import Cfg as Cfg6
from provbias.a6.engine import run_all as run_a6
from provbias.a7 import joint as J
from provbias.a7 import report as R
from provbias.a7.common import artifacts, require_frozen_a7
from provbias.a7.engine import Cfg, run_all
from test_a6 import _params as _params6
from test_a6 import _project as _project6

ALPHAS = np.logspace(-3, 3, 7)
RHOS = np.array([0, 0.1, 1.0, 10.0, 1000.0])


def _data(n=24, d=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([1] * 15 + [0] * (n - 15))
    X = rng.normal(size=(n, d)) / np.sqrt(d) + 0.05 * y[:, None]
    Z = np.column_stack([y + rng.normal(size=n), rng.normal(size=n)])
    return y, X, (Z - Z.mean(0)) / Z.std(0), rng


# ----------------------------------------------------------------------------- classificador
def test_joint_loo_equals_ridge_on_augmented_features():
    """Mesmas perdas e mesmo modelo que o ridge do A6 com o atributo raiz(ρ)·z acrescentado (o LOO do A6
    já é conferido por força bruta em test_a6)."""
    y, X, Z, _ = _data()
    f = J.joint_loo(X @ X.T, y, Z, ALPHAS, RHOS)
    for m in range(2):
        per_rho = [C6.ridge_loo(X @ X.T + rho * np.outer(Z[:, m], Z[:, m]), y, ALPHAS) for rho in RHOS]
        np.testing.assert_allclose(f.losses[:, :, m], np.column_stack([p[3] for p in per_rho]), rtol=1e-7)
        c, b, _, _ = per_rho[int(np.flatnonzero(RHOS == f.rho[m])[0])]
        i, j = np.unravel_index(np.argmin(f.losses[:, :, m]), f.losses.shape[:2])
        assert (f.alpha[m], f.rho[m]) == (ALPHAS[i], RHOS[j])
        one = C6.ridge_loo(X @ X.T + f.rho[m] * np.outer(Z[:, m], Z[:, m]), y, np.array([f.alpha[m]]))
        np.testing.assert_allclose(f.c[:, m], one[0], atol=1e-9)
        assert f.b[m] == pytest.approx(one[1], abs=1e-9)


def test_rho_zero_is_the_a6_control_and_sparse_equals_dense():
    y, X, Z, _ = _data(seed=1)
    items = np.r_[0:8, 15:21]
    s, f, share = J.Joint(X, ALPHAS, [0.0]).scores(items, y[items], Z)
    ref, al = C6.FewShot(X, ALPHAS).scores(items, y[items])
    np.testing.assert_allclose(s[:, 0], ref, atol=1e-10)
    np.testing.assert_allclose(s[:, 1], ref, atol=1e-10)
    assert f.alpha[0] == al and np.all(share == 0)
    a, _, _ = J.Joint(X, ALPHAS, RHOS).scores(items, y[items], Z)
    b, _, _ = J.Joint(sparse.csr_matrix(X), ALPHAS, RHOS).scores(items, y[items], Z)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_large_penalty_and_rho_recover_the_detector_ranking():
    y, X, Z, _ = _data(seed=2)
    items = np.r_[0:8, 15:21]
    s, _, share = J.Joint(X, [1e6], [1e6]).scores(items, y[items], Z)
    assert abs(np.corrcoef(s[:, 0], Z[:, 0])[0, 1]) > 0.999 and share[0] > 0.99


def test_unlabelled_labels_never_enter():
    y, X, Z, _ = _data(seed=3)
    items = np.r_[0:8, 15:21]
    y2 = y.copy()
    y2[np.setdiff1d(np.arange(y.size), items)] ^= 1
    f = J.Joint(X, ALPHAS, RHOS)
    np.testing.assert_array_equal(f.scores(items, y[items], Z)[0], f.scores(items, y2[items], Z)[0])


# ----------------------------------------------------------------------------- projeto sintético
def _params():
    p = _params6()
    p["a4"].update(k_grid=[10, 40], k_main=40, n_point_draws=10, n_point_splits=2, n_boot=4)
    p["a6"].update(n_boot=16)
    p["a7"].update(n_jobs=1, chunk=6)
    return p


def _project(tmp_path, params, lift, noise_detector=False):
    """Projeto do A6 + saídas do A6 geradas pelo motor congelado dele."""
    paths = _project6(tmp_path, params, lift=lift)
    if noise_detector:
        f = paths.root / params["a6"]["predictions"]
        P = pd.read_parquet(f)
        rng = np.random.default_rng(9)
        for c in [c for c in P if c.startswith("score_")]:
            m = (P["protocol"] == "LODO").to_numpy()
            P.loc[m, c] = rng.permutation(P.loc[m, c].to_numpy())
        P.to_parquet(f, index=False)
    D, B = run_a6(load_sources(paths, params), Cfg6.from_params(params), 1, 100)
    for k, t in (("a6_draws", D), ("a6_base", B)):
        g = paths.root / params["a7"][k]
        g.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(g, index=False)
    return paths


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    params = _params()
    return _project(tmp_path_factory.mktemp("a7"), params, lift=0.5), params


def test_chunks_do_not_change_results(planted):
    paths, params = planted
    src = load_sources(paths, params)
    cfg = Cfg.from_params(params)
    pd.testing.assert_frame_equal(run_all(src, cfg, 1, 6), run_all(src, cfg, 1, 1000))


def test_end_to_end_with_complementary_signals(planted):
    paths, params = planted
    params = {**copy.deepcopy(params), "_a7_out": str(paths.root / "results" / "a7" / "exploratory")}
    _, n = R.run_joint(paths, params)
    assert n["checks"]["V2_a6"]["max_abs_diff"] <= 1e-12
    assert set(n["decisions"]) == {f"{h}·{m}" for h in ("H9a", "H9b", "H9c") for m in ("rw", "poe")}
    assert n["decisions"]["H9a·poe"] == R.SUP and n["decisions"]["H9a·rw"] == R.SUP     # detector informativo plantado
    out = paths.root / "results" / "a7" / "exploratory"
    H = pd.read_csv(out / "hypotheses_a7.csv").set_index("hipotese")
    C = pd.read_csv(out / "r1_budget_contrasts.csv")
    L = pd.read_csv(out / "r1_budget_levels.csv")
    lv = L[L["k"] == 40].set_index(["receita", "detector"])["estimativa"]
    for m in ("rw", "poe"):                                       # contrastes = diferenças dos níveis
        j = lv[("conjunto", m)]
        assert H.loc[f"H9a·{m}", "estimativa"] == pytest.approx(j - lv[("só os rótulos", "—")], abs=1e-9)
        assert H.loc[f"H9b·{m}", "estimativa"] == pytest.approx(j - lv[("detector, limiar ajustado", m)], abs=1e-9)
        assert H.loc[f"H9c·{m}", "estimativa"] == pytest.approx(j - lv[("conjunto", "erm")], abs=1e-9)
    assert len(C) == 2 * (3 + 3 + 2)
    S = pd.read_csv(out / "sensitivity.csv")
    assert S["sensibilidade"].nunique() == 1 + 1 + 3 + 1 + 1
    assert (pd.read_csv(out / "n1_placebo.csv")["dp_semente"] == 0).all()
    M = pd.read_csv(out / "r2_mixture.csv")
    big = M[M["k"] == 40].groupby("detector")["fracao_variancia_do_detector"].mean()
    assert big["poe"] > big["placebo"]                            # o peso vai para o sinal, não para o ruído
    assert (out / "fig_a7_budget.png").exists() and (out / "fig_a7_sources.png").exists()

    f = paths.root / params["a7"]["a6_draws"]
    A = pd.read_parquet(f)
    B = A.copy()
    B.loc[B.index[(B["model"] == "poe") & (B["k"] == 40)][0], "K2"] += 1e-6
    B.to_parquet(f, index=False)
    with pytest.raises(RuntimeError, match="V2"):
        R.run_joint(paths, params)
    A.to_parquet(f, index=False)


def test_uninformative_detector_is_not_supported(tmp_path):
    params = _params()
    paths = _project(tmp_path, params, lift=0.0, noise_detector=True)
    params["_a7_out"] = str(paths.root / "results" / "a7" / "exploratory")
    _, n = R.run_joint(paths, params)
    assert n["decisions"]["H9a·poe"] != R.SUP and n["decisions"]["H9a·rw"] != R.SUP


def test_single_class_draw_falls_back_to_detector(planted):
    paths, params = planted
    from provbias.a4.engine import Draw
    from provbias.a7.engine import Models, one_draw

    src = load_sources(paths, params)["s1"]
    cfg = Cfg.from_params(params)
    ones = np.flatnonzero(src.y == 1)[:10]
    mask = np.ones(src.y.size, dtype=bool)
    mask[ones] = False
    r = pd.DataFrame(one_draw(src, np.arange(src.y.size), Draw(ones, mask), 10, Models(src, cfg), cfg)).set_index("model")
    assert r.loc["joint_poe", "K2"] == pytest.approx(r.loc["poe", "K2"]) and r.loc["joint_poe", "fallback"] == 1


def test_conjunction_needs_both():
    H = pd.DataFrame({"hipotese": ["H9a·rw", "H9b·rw", "H9c·rw"], "decisao": [R.SUP, R.SUP, R.REF], "direcao": ["positivo"] * 3})
    assert R.conjunction(H, ["rw"])["uso_conjunto"].tolist() == [R.SUP]      # H9c não entra na conjunção
    H.loc[0, "decisao"] = R.INC
    assert R.conjunction(H, ["rw"])["uso_conjunto"].tolist() == [R.INC]


def test_a7_gate(planted):
    import yaml

    from provbias.experiments.gate import PreregistrationError
    from provbias.utils.hashing import sha256_file

    paths, params = planted
    f = paths.root / "projeto" / "preregistro_A7.yaml"
    f.parent.mkdir(exist_ok=True)
    doc = {"status": "draft", "studies": ["a7-joint"], "corpus_sha256": sha256_file(paths.corpus),
           "artifacts_sha256": {k: sha256_file(v) for k, v in artifacts(paths, params).items()}}
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a7(paths, params, "a7-joint")
    doc["status"] = "frozen"
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert require_frozen_a7(paths, params, "a7-joint") == "confirmatory"
    doc["artifacts_sha256"][params["a7"]["a6_draws"]] = "0" * 64
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a7(paths, params, "a7-joint")
