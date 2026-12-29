"""Testes do adendo A6 (mitigação no treino + k rótulos no limiar). Só dados sintéticos."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import Ridge

from provbias.a4.engine import run_source
from provbias.a6 import control as C
from provbias.a6 import report as R
from provbias.a6.common import artifacts, load_sources, require_frozen_a6
from provbias.a6.engine import Cfg, run_all, run_chunk
from provbias.config import load_params
from provbias.paths import Paths

MODELS = ("erm", "erm_r1", "erm_r2", "rw", "poe", "adv", "dro")


# ----------------------------------------------------------------------------- controle
def _fewshot_data(n=24, d=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([1] * 15 + [0] * (n - 15))
    return y, rng.normal(size=(n, d)) / np.sqrt(d) + 0.1 * y[:, None], rng


def test_ridge_dual_matches_sklearn_and_brute_force_loo():
    y, X, rng = _fewshot_data()
    t = 2 * y - 1.0
    w = np.where(y == 1, y.size / (2 * y.sum()), y.size / (2 * (y.size - y.sum())))
    alphas = np.logspace(-3, 3, 7)
    c, b, al, losses = C.ridge_loo(X @ X.T, y, alphas)
    sk = Ridge(alpha=al).fit(X, t, sample_weight=w)
    Z = rng.normal(size=(9, X.shape[1]))
    np.testing.assert_allclose(Z @ (X.T @ c) + b, sk.predict(Z), atol=1e-9)
    brute = []
    for a in alphas:
        e = []
        for i in range(y.size):
            m = np.arange(y.size) != i
            e.append(t[i] - Ridge(alpha=a).fit(X[m], t[m], sample_weight=w[m]).predict(X[[i]])[0])
        brute.append(np.sum(w * np.square(e)))
    np.testing.assert_allclose(losses, brute, rtol=1e-7)
    assert al == alphas[int(np.argmin(brute))]


def test_fewshot_sparse_equals_dense_and_single_class_is_constant():
    y, X, _ = _fewshot_data(seed=1)
    items = np.r_[0:6, 15:20]
    a, ala = C.FewShot(X, [0.1, 1, 10]).scores(items, y[items])
    b, alb = C.FewShot(sparse.csr_matrix(X), [0.1, 1, 10]).scores(items, y[items])
    np.testing.assert_allclose(a, b, atol=1e-10)
    assert ala == alb
    s, al = C.FewShot(X, [1.0]).scores(np.arange(5), y[:5])
    assert np.all(s == 1.0) and np.isnan(al)


def test_control_uses_only_the_labels_it_was_given():
    y, X, _ = _fewshot_data(seed=2)
    items = np.r_[0:5, 16:21]
    f = C.FewShot(X, [0.1, 1.0])
    y2 = y.copy()
    y2[np.setdiff1d(np.arange(y.size), items)] ^= 1            # muda os rótulos NÃO sorteados
    np.testing.assert_array_equal(f.scores(items, y[items])[0], f.scores(items, y2[items])[0])


# ----------------------------------------------------------------------------- projeto sintético
def _params():
    p = copy.deepcopy(load_params(Paths.discover()))
    p["a4"].update(k_grid=[10, 20], k_main=20, n_point_draws=12, n_point_splits=4, n_boot=8)
    p["a6"].update(n_boot=20, n_jobs=1, chunk=7)
    return p


def _project(tmp_path, params, lift=0.0, seed=0):
    """3 fontes elegíveis + 1 inelegível; ``lift`` = sinal extra dos métodos mitigados sobre o ERM."""
    rng = np.random.default_rng(seed)
    paths = Paths(tmp_path)
    rows, emb = [], []
    for s, n, prior in (("s1", 260, 0.4), ("s2", 300, 0.7), ("s3", 240, 0.5), ("s9", 60, 0.95)):
        y = (rng.random(n) < prior).astype(int)
        for i in range(n):
            rows.append({"rid": f"{s}:{i:04d}", "source": s, "label": "fake" if y[i] else "true", "keep": True,
                         "cluster_id": f"{s}:{i // 2 if i < 40 else i}", "text": " ".join(rng.choice([f"w{j}" for j in range(50)], 12))})
        emb.append(rng.normal(size=(n, 16)) + 0.3 * y[:, None])
    c = pd.DataFrame(rows)
    y = (c["label"] == "fake").to_numpy().astype(int)

    def score(sig):
        return 1 / (1 + np.exp(-(1.5 + sig * (2 * y - 1) + rng.normal(size=y.size))))     # deslocado: limiar 0,5 ruim

    P = pd.DataFrame({"rid": c["rid"], "source": c["source"], "y": y, "fold": c["source"], "protocol": "LODO",
                      **{f"score_{m}": score(0.6 + (lift if m in ("rw", "poe") else 0)) for m in MODELS}})
    G = P.assign(protocol="RG", fold="0", score_erm_r1=np.nan, score_erm_r2=np.nan)
    G["score_erm"] = score(2.0)
    perm = rng.permutation(len(c))                                # ordem do corpus ≠ ordem dos embeddings
    a = params["a6"]
    for f in (a["predictions"], a["a5_seed_table"], a["control"]["embeddings"]):
        (paths.root / f).parent.mkdir(parents=True, exist_ok=True)
    c.to_parquet(paths.corpus, index=False)
    pd.concat([G, P]).sample(frac=1, random_state=1).to_parquet(paths.root / a["predictions"], index=False)
    np.save(paths.root / a["control"]["embeddings"], np.concatenate(emb)[perm].astype(np.float32))
    c["rid"].iloc[perm].to_frame().to_parquet(paths.root / a["control"]["embeddings_index"], index=False)
    # réplicas e tabela "do A5", geradas pelo motor congelado do A4
    cfg4 = Cfg.from_params(params).a4
    src = load_sources(paths, params)
    reps, tab = [], []
    for s, e in src.items():
        five = {m: (e.id_erm if m == "erm" else e.id_erm * 0.9, e.ood[m]) for m in ("erm", "rw", "poe", "adv", "dro")}
        reps += run_source(e.y, five, s, cfg4)
        from provbias.a4.methods import macro_f1_at
        tab.append({"fonte": s, "metrica": "macro_f1", **{m: macro_f1_at(e.y, e.ood[m], 0.5) for m in MODELS}})
    pd.DataFrame(reps).to_parquet(paths.root / a["a5_replicates"], index=False)
    pd.DataFrame(tab).to_csv(paths.root / a["a5_seed_table"], index=False)
    return paths


def test_load_sources_aligns_embeddings_and_filters_ineligible(tmp_path):
    params = _params()
    paths = _project(tmp_path, params)
    src = load_sources(paths, params)
    assert sorted(src) == ["s1", "s2", "s3"]                       # s9 tem < 50 verdadeiras
    idx = pd.read_parquet(paths.root / params["a6"]["control"]["embeddings_index"])["rid"].tolist()
    E = np.load(paths.root / params["a6"]["control"]["embeddings"])
    e = src["s2"]
    np.testing.assert_array_equal(e.emb[5], E[idx.index(e.rids[5])])
    assert list(e.rids) == sorted(e.rids)


def test_chunks_do_not_change_results(tmp_path):
    params = _params()
    src = load_sources(_project(tmp_path, params), params)
    cfg = Cfg.from_params(params)
    d1, b1 = run_all(src, cfg, 1, 7)
    d2, b2 = run_all(src, cfg, 1, 1000)
    pd.testing.assert_frame_equal(d1, d2)
    pd.testing.assert_frame_equal(b1, b2)


def test_cluster_exclusion_removes_neighbours_of_labelled_items(tmp_path):
    params = _params()
    src = load_sources(_project(tmp_path, params), params)["s1"]
    d, _ = run_chunk(src, Cfg.from_params(params), "point", 0, 12)
    m = d[(d["k"] == 20) & (d["model"] == "erm")]
    assert (m["K2"] != m["K2x"]).any()                             # há pares quase duplicados
    src.clusters = np.arange(src.y.size)
    d2, _ = run_chunk(src, Cfg.from_params(params), "point", 0, 12)
    m2 = d2[(d2["k"] == 20) & (d2["model"] == "erm")]
    np.testing.assert_array_equal(m2["K2"], m2["K2x"])             # sem vizinhos, nada muda


def test_end_to_end_reproduces_a5_and_detects_mismatch(tmp_path):
    params = _params()
    paths = _project(tmp_path, params, lift=1.2)
    params["_a6_out"] = str(paths.root / "results" / "a6" / "exploratory")
    _, n = R.run_combine(paths, params)
    assert n["checks"]["V2_a5_engine"]["max_abs_diff"] <= 1e-12 and n["checks"]["V3_seed_table"]["ok"]
    assert set(n["decisions"]) == {"H8a·rw", "H8a·poe", "H8b·rw", "H8b·poe"}
    assert all(v == R.SUP for v in n["decisions"].values())        # efeito grande plantado
    out = paths.root / "results" / "a6" / "exploratory"
    H = pd.read_csv(out / "hypotheses_a6.csv")
    assert (H["nivel"] == 0.9875).all() and (H["dp_semente"] > 0).all()
    F = pd.read_csv(out / "r1_r2_effects.csv")
    for m in ("rw", "poe"):                                        # os efeitos fecham a conta
        e = F[F["metodo"] == m].set_index("efeito")["estimativa"]
        assert e["mitigação, com limiar 0,5"] + e["20 rótulos no limiar, no modelo mitigado"] == pytest.approx(
            e["receita completa − ERM com limiar 0,5"], abs=1e-9)
        assert e["mitigação, com 20 rótulos (H8a)"] == pytest.approx(
            H.set_index("hipotese").loc[f"H8a·{m}", "estimativa"], abs=1e-9)
    S = pd.read_csv(out / "sensitivity.csv")
    assert S["sensibilidade"].nunique() == 1 + 1 + 3 + 1 + 1
    assert (out / "fig_a6_recipes.png").exists() and (out / "report_a6.md").exists()

    A = pd.read_parquet(paths.root / params["a6"]["a5_replicates"])
    i = A.index[(A["metric"] == "OOD_K2@20") & (A["rep"] == 3)][0]
    A.loc[i, "value"] += 1e-4
    A.to_parquet(paths.root / params["a6"]["a5_replicates"], index=False)
    with pytest.raises(RuntimeError, match="V2"):
        R.run_combine(paths, params)


def test_no_planted_effect_is_not_supported(tmp_path):
    params = _params()
    paths = _project(tmp_path, params, lift=0.0, seed=3)
    params["_a6_out"] = str(paths.root / "results" / "a6" / "exploratory")
    _, n = R.run_combine(paths, params)
    assert n["decisions"]["H8a·rw"] != R.SUP and n["decisions"]["H8a·poe"] != R.SUP


# ----------------------------------------------------------------------------- regras e estimador
def test_decision_rules():
    assert R.decide(0.04, 0.01, 0.07, 0.03) == R.SUP
    assert R.decide(0.02, 0.01, 0.029, 0.03) == R.REF and R.direction(0.01, 0.029) == "positivo"
    assert R.decide(0.02, 0.01, 0.04, 0.03) == R.INC
    assert R.decide(0.04, -0.01, 0.09, 0.03) == R.INC
    H = pd.DataFrame({"hipotese": ["H8a·rw", "H8b·rw"], "decisao": [R.INC, R.REF], "direcao": ["positivo"] * 2})
    assert R.conjunction(H, ["rw"])["receita_completa"].tolist() == [R.REF]


def test_seed_noise_variance_formula():
    """Mesma fórmula do A5: Var = (1/S²) Σ σ²_s (1 + 1/3) em método − ERM; sem ruído no controle."""
    V = R.Values.__new__(R.Values)
    vals = {"a": (0.50, 0.54, 0.52), "b": (0.60, 0.60, 0.66)}
    V.v = {(s, m, "Q"): np.full(5, x) for s, v in vals.items() for m, x in zip(("erm", "erm_r1", "erm_r2"), v, strict=True)}
    V.v.update({(s, "rw", "Q"): np.full(5, 0.7) for s in vals})
    V.v.update({(s, "only_bert", "Q"): np.full(5, 0.6) for s in vals})
    E = R.Estimator(V, ["a", "b"], ["erm", "erm_r1", "erm_r2"], 1)
    var = [np.var(v, ddof=1) for v in vals.values()]
    c = E.contrast("t", "rw", E.q("Q"), E.q("Q"))
    assert c["sd_seed"] == pytest.approx(np.sqrt(sum(var) * (1 + 1 / 3)) / 2)
    assert c["point"] == pytest.approx(0.7 - np.mean([0.52, 0.62]))
    c = E.contrast("t", "rw", E.q("Q"), None, lambda s, m: V.get(s, "only_bert", "Q"))
    assert c["sd_seed"] == pytest.approx(np.sqrt(sum(var)) / 2) and c["point"] == pytest.approx(0.1)


def test_a6_gate(tmp_path):
    import yaml

    from provbias.experiments.gate import PreregistrationError
    from provbias.utils.hashing import sha256_file

    params = _params()
    paths = _project(tmp_path, params)
    f = paths.root / "projeto" / "preregistro_A6.yaml"
    f.parent.mkdir()
    doc = {"status": "draft", "studies": ["a6-combine"], "corpus_sha256": sha256_file(paths.corpus),
           "artifacts_sha256": {k: sha256_file(v) for k, v in artifacts(paths, params).items()}}
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a6(paths, params, "a6-combine")
    doc["status"] = "frozen"
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert require_frozen_a6(paths, params, "a6-combine") == "confirmatory"
    t = paths.root / params["a6"]["a5_seed_table"]
    t.write_text(t.read_text() + "\n", encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_a6(paths, params, "a6-combine")
