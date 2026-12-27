"""Testes do adendo A4 (calibração e limiar fora da fonte). Só dados sintéticos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from provbias.a4 import methods as M


def _sk_macro(y, s, t):
    return f1_score(y, (s >= t).astype(int), average="macro", labels=[0, 1], zero_division=0)


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(5, 60))
        y = rng.integers(0, 2, n)
        s = np.round(rng.random(n), 1)
        t = float(rng.random())
        assert M.macro_f1_at(y, s, t) == pytest.approx(_sk_macro(y, s, t), abs=1e-12)


def test_best_threshold_matches_brute_force_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(4, 80))
        y = rng.integers(0, 2, n)
        s = np.round(rng.random(n), 1)          # muitos empates
        t, f = M.best_threshold(y, s)
        cands = np.concatenate([np.unique(s), [np.inf, -np.inf]])
        brute = max(_sk_macro(y, s, c) for c in cands)
        assert f == pytest.approx(brute, abs=1e-12)
        assert M.macro_f1_at(y, s, t) == pytest.approx(f, abs=1e-12)


def test_quantile_threshold_sets_predicted_rate():
    s = np.random.default_rng(2).random(10000)
    for pi in (0.1, 0.5, 0.85):
        assert np.mean(s >= M.quantile_threshold(s, pi)) == pytest.approx(pi, abs=0.002)


def _label_shift(pi_target, n=20000, seed=3):
    """Posteriores CALIBRADAS para priori 0,5 (classes N(±1, 1)); alvo com priori ``pi_target``."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pi_target).astype(int)
    x = rng.normal(np.where(y == 1, 1.0, -1.0), 1.0)
    return y, M.sigmoid(2 * x)                   # log-razão de verossimilhança = 2x


def test_em_recovers_prior_under_pure_label_shift():
    for pi in (0.2, 0.5, 0.88):
        y, p = _label_shift(pi)
        est, interior = M.em_prior(p)
        assert interior and est == pytest.approx(y.mean(), abs=0.02)


def test_em_direct_equals_iterative_fixed_point():
    y, p = _label_shift(0.7, n=3000)
    assert M.em_prior(p)[0] == pytest.approx(M.em_prior_iterative(p), abs=1e-7)


def test_prior_ratio_threshold_equals_adjusted_posterior_rule():
    s = np.random.default_rng(4).random(5000)
    for pi in (0.15, 0.5, 0.9):
        t = M.prior_ratio_threshold(pi)
        assert np.array_equal(s >= t, M.adjust_posterior(s, pi) >= 0.5) or \
            np.sum((s >= t) != (M.adjust_posterior(s, pi) >= 0.5)) <= 1   # só o ponto exato do limiar


def test_platt_shrinks_to_identity_and_is_monotone():
    rng = np.random.default_rng(5)
    z = rng.normal(0, 2, 200)
    y = (rng.random(200) < M.sigmoid(1.5 * z - 1)).astype(int)
    a, b = M.platt_fit(z, y, lam=1e9)
    assert a == pytest.approx(1.0, abs=1e-6) and b == pytest.approx(0.0, abs=1e-6)
    a, b = M.platt_fit(z, y, lam=1e-6, balanced=False)
    assert a == pytest.approx(1.5, abs=0.5) and a > 0
    assert roc_auc_score(y, M.sigmoid(a * z + b)) == pytest.approx(roc_auc_score(y, z), abs=1e-12)


def test_platt_matches_sklearn_when_unpenalized():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(8)
    for skew in (0.5, 0.85):
        z = rng.normal(-1, 1.5, 400)
        y = (rng.random(400) < M.sigmoid(1.2 * z + (2.0 if skew > 0.5 else 0.0))).astype(int)
        a, b = M.platt_fit(z, y, lam=1e-9, balanced=False)
        lr = LogisticRegression(C=1e9, max_iter=10000, tol=1e-12).fit(z[:, None], y)
        assert a == pytest.approx(lr.coef_[0, 0], abs=1e-3) and b == pytest.approx(lr.intercept_[0], abs=1e-3)


def test_temperature_never_changes_decisions_at_half():
    rng = np.random.default_rng(6)
    s = rng.random(3000)
    y = (rng.random(3000) < s).astype(int)
    z = M.logit(s)
    T = M.temperature_fit(z, y)
    assert T > 0
    assert np.array_equal(M.sigmoid(z / T) >= 0.5, s >= 0.5)


# ----------------------------------------------------------------------------- ponta a ponta
def _project(tmp_path, n_per=300):
    from provbias.paths import Paths

    rng = np.random.default_rng(7)
    root = tmp_path
    (root / "configs").mkdir()
    (root / "params.yaml").write_text("seed: 1\n", encoding="utf-8")
    srcs = {"s1": 0.5, "s2": 0.8, "s3": 0.3, "tiny": 0.95}
    rows, preds = [], {m: [] for m in ("tfidf", "frozen", "ft")}
    for s, pi in srcs.items():
        n = n_per if s != "tiny" else 60
        y = (rng.random(n) < pi).astype(int)
        for i in range(n):
            rid = f"{s}:{i:04d}"
            rows.append({"rid": rid, "source": s, "label": "fake" if y[i] else "true", "keep": True})
        for j, m in enumerate(preds):
            x = rng.normal(np.where(y == 1, 1.0, -1.0) * (1 + 0.3 * j), 1.0)
            shift = {"s1": 1.5, "s2": -2.0, "s3": 1.0, "tiny": 0.5}[s]
            for proto, z in (("RG", 2 * x), ("LODO", 2 * x + shift)):
                for i in range(n):
                    preds[m].append({"scenario": "main", "protocol": proto, "fold": "0", "rid": f"{s}:{i:04d}",
                                     "score_F1": float(M.sigmoid(z[i]))})
    corpus = pd.DataFrame(rows)
    (root / "data" / "processed").mkdir(parents=True)
    corpus.to_parquet(root / "data" / "processed" / "corpus.parquet")
    models = {}
    for m, P in preds.items():
        P = pd.DataFrame(P)
        pp = root / "pred" / f"{m}.parquet"
        pp.parent.mkdir(exist_ok=True)
        P.to_parquet(pp)
        h = []
        for s in ("s1", "s2", "s3"):
            g = corpus[corpus["source"] == s]
            yy = (g["label"] == "fake").astype(int).to_numpy()
            sid = P[P.protocol == "RG"].set_index("rid").loc[g["rid"], "score_F1"].to_numpy()
            sod = P[P.protocol == "LODO"].set_index("rid").loc[g["rid"], "score_F1"].to_numpy()
            h.append({"source": s, "metric": "macro_f1", "id_rg": _sk_macro(yy, sid, 0.5), "ood_lodo": _sk_macro(yy, sod, 0.5)})
        hp = root / "h3a" / f"{m}.csv"
        hp.parent.mkdir(exist_ok=True)
        pd.DataFrame(h).to_csv(hp, index=False)
        models[m] = {"label": m, "predictions": f"pred/{m}.parquet", "h3a": f"h3a/{m}.csv"}
    params = {"seed": 1, "a4": {
        "scenario": "main", "id_protocol": "RG", "ood_protocol": "LODO", "min_per_class": 50, "models": models,
        "primary_model": "ft", "k_grid": [10, 20], "k_main": 20, "pi_train": 0.5, "em": {"tol": 1e-10, "clip": 1e-12},
        "platt": {"lambda": 1.0}, "ece_bins": 15, "n_point_draws": 20, "n_point_splits": 5, "n_boot": 30, "n_jobs": 1,
        "min_oracle_gain": 0.02,
        "hypotheses": {"h6a": {"support": 0.5, "support_ci_low": 0.35, "refute": 0.2},
                       "h6b": {"method": "U2", "support": 0.25, "refute_ci_high": 0.1},
                       "h6c": {"method": "K1", "k": 20, "support": 0.5, "support_ci_low": 0.25, "refute_ci_high": 0.25}}}}
    return Paths(root), params


def test_a4_end_to_end_deterministic(tmp_path):
    from provbias.a4.common import load_sources
    from provbias.a4.report import run_calibration

    paths, params = _project(tmp_path)
    data, eligible = load_sources(paths, params)
    assert eligible == ["s1", "s2", "s3"]                         # "tiny" tem < 50 verdadeiras
    _, notes = run_calibration(paths, params)
    assert notes["v3_v4_ok"]
    out = paths.root / "results" / "a4"
    S = pd.read_csv(out / "summary_aggregate.csv")
    dec = pd.read_csv(out / "hypotheses_a4.csv")
    assert set(dec["hipotese"]) == {f"{h}·{m}" for h in ("H6a", "H6b", "H6c") for m in ("tfidf", "frozen", "ft")}
    # limiar deslocado por construção: o oráculo deve recuperar boa parte e a decomposição fechar
    ft = S[S["model"] == "ft"].set_index("quantity")["point"]
    assert ft["oracle_gain"] > 0.05
    assert ft["drop"] == pytest.approx(ft["rank_drop"] + ft["thr_component"], abs=1e-12)
    # AUROC idêntico entre métodos (monótonos) e reprodução do H3a (V2) checados dentro da execução
    rep1 = pd.read_parquet(paths.root / "data" / "processed" / "a4" / "replicates.parquet")
    _, _ = run_calibration(paths, params)
    rep2 = pd.read_parquet(paths.root / "data" / "processed" / "a4" / "replicates.parquet")
    pd.testing.assert_frame_equal(rep1, rep2)                    # determinismo (V6)
    assert (out / "fig_a4_gap_k.png").exists() and (out / "report_a4.md").exists()


def test_a4_gate_blocks_unfrozen_and_changed_artifacts(tmp_path):
    import yaml

    from provbias.a4.common import artifacts, require_frozen_a4
    from provbias.experiments.gate import PreregistrationError
    from provbias.utils.hashing import sha256_file

    paths, params = _project(tmp_path)
    y = paths.root / "projeto" / "preregistro_A4.yaml"
    y.parent.mkdir()
    doc = {"status": "draft", "studies": ["a4-calibration"], "corpus_sha256": sha256_file(paths.corpus),
           "artifacts_sha256": {k: sha256_file(v) for k, v in artifacts(paths, params).items()}}
    y.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a4(paths, params, "a4-calibration")
    doc["status"] = "frozen"
    y.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert require_frozen_a4(paths, params, "a4-calibration") == "confirmatory"
    p = paths.root / "h3a" / "ft.csv"
    p.write_text(p.read_text() + "\n", encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a4(paths, params, "a4-calibration")
