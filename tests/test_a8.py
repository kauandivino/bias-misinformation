"""Testes do adendo A8 (soma de escores em detectores novos). Só dados sintéticos e um BERT minúsculo."""

from __future__ import annotations

import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from provbias.a6.common import load_sources
from provbias.a7.engine import Cfg as Cfg7
from provbias.a7.engine import run_all as run_a7
from provbias.a8 import report as R
from provbias.a8.common import Job, artifacts, jobs, require_frozen_a8
from provbias.a8.engine import Cfg, Det, PartSource, run_chunk
from provbias.a8.linear import fit_offset_logreg
from provbias.config import load_params
from provbias.eval.metrics import auroc
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file

REAL = load_params(Paths.discover())


# ----------------------------------------------------------------------------- matriz e parâmetros
def test_matrix_of_the_real_params():
    a = REAL["a8"]
    core, opt, every = (jobs(a, t) for t in ("nucleo", "opcional", "tudo"))
    fits = [j for j in core if j.kind == "fit"]
    assert (len(core), len(fits), len(opt), len(every)) == (53, 50, 12, 65)
    assert [j.kind for j in core[:3]] == ["emb"] * 3
    assert all(j.method == "poe" and j.replicate == 1 and j.adapt for j in fits[:15])       # prioridade
    assert not any(j.method == "erm" and j.encoder == "bertimbau_base" for j in fits)        # já existem no A5
    assert not any(j.replicate == 0 for j in fits) and sum(j.adapt for j in every) == 15     # sementes novas
    for e in {j.encoder for j in every}:
        assert len(a["encoders"][e]["revision"]) == 40 and len(a["encoders"][e]["weights_sha256"]) == 64
    assert a["encoders"]["bertimbau_base"]["revision"] == REAL["encoders"]["bertimbau_base"]["revision"]
    with pytest.raises(ValueError):
        jobs(a, "outro")


# ----------------------------------------------------------------------------- PoE linear
def test_offset_logreg_matches_sklearn_without_offset_and_undoes_a_source_shortcut():
    rng = np.random.default_rng(0)
    n = 1500
    s = rng.integers(0, 2, n)
    y = (rng.random(n) < np.where(s == 1, 0.9, 0.1)).astype(int)
    X = np.column_stack([y + rng.normal(size=n), s + 0.1 * rng.normal(size=n)])               # sinal fraco, atalho forte
    w, b = fit_offset_logreg(X, y, np.zeros(n), 1.0)
    ref = LogisticRegression(C=1.0, tol=1e-10, max_iter=5000).fit(X, y)
    np.testing.assert_allclose(np.r_[w, b], np.r_[ref.coef_[0], ref.intercept_], atol=1e-4)
    ws, bs = fit_offset_logreg(sparse.csr_matrix(X), y, np.zeros(n), 1.0)
    np.testing.assert_allclose(np.r_[ws, bs], np.r_[w, b], atol=1e-5)
    wp, _ = fit_offset_logreg(X, y, np.where(s == 1, 1, -1) * np.log(9.0), 1.0)
    assert abs(wp[1]) < 0.15 * abs(w[1]) and wp[0] > 0.5                                     # o atalho some; o sinal fica


# ----------------------------------------------------------------------------- motor
def _source(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.45).astype(int)
    X = rng.normal(size=(n, 20)) + 0.35 * y[:, None]
    X = (X / np.sqrt(20)).astype(np.float32)
    p = lambda sig: 1 / (1 + np.exp(-(1 + sig * (2 * y - 1) + rng.normal(size=n))))          # noqa: E731
    dets = [Det("m", me, r, "loc", p(0.7), X + 0.1 * y[:, None].astype(np.float32)) for me in ("poe", "erm") for r in (1, 2)]
    return PartSource(f"s{seed}", y, np.arange(n) // 2, {"loc": X}, dets)


CFG = Cfg((10, 20), 20, 12, 10, 3, tuple(np.logspace(-3, 3, 7)), 7)


def test_engine_is_chunk_invariant_and_ignores_unlabelled_labels():
    s = _source()
    for kind in ("point", "boot"):
        a = run_chunk(s, CFG, kind, 0, 6)
        b = pd.concat([run_chunk(s, CFG, kind, 0, 2), run_chunk(s, CFG, kind, 2, 6)], ignore_index=True)
        pd.testing.assert_frame_equal(a, b)
    from provbias.a4.engine import kdraw
    from provbias.a8.engine import Models, one_draw

    ids = np.arange(s.y.size)
    d = kdraw(ids, 20, np.random.default_rng(0))
    assert not d.eval_mask[d.cal_pos].any()                                                  # rotulados fora da avaliação
    r1 = one_draw(s, ids, d, 20, Models(s, CFG), CFG, True)
    t = copy.deepcopy(s)
    t.y = np.where(d.eval_mask, 1 - s.y, s.y)                                                # inverte só os não rotulados
    r2 = one_draw(t, ids, d, 20, Models(t, CFG), CFG, True)
    for m in r1:
        assert r1[m][2] == pytest.approx(1 - r2[m][2], abs=1e-12)                            # mesmos escores, rótulos trocados


def test_contrast_is_the_mean_of_paired_differences_and_seed_noise_is_between_seeds():
    src = [_source(seed=i) for i in range(3)]
    D = pd.concat([run_chunk(s, CFG, k, 0, n) for s in src for k, n in (("point", 12), ("boot", 10))], ignore_index=True)
    E = R.Est(R.Store(D), [s.name for s in src], src[0].dets, 7, "g")
    c = E.contrast("x", *R.CON["H10b"], 20)
    P = D[(D["kind"] == "point") & (D["k"] == 20)].groupby(["source", "model"])["f1"].mean().unstack()
    d = np.array([[P.loc[s, f"sum|m_poe_r{r}"] - P.loc[s, f"det|m_poe_r{r}"] for r in (1, 2)] for s in P.index])
    assert c["point"] == pytest.approx(d.mean(), abs=1e-12)
    assert c["sd_seed"] == pytest.approx(np.sqrt((d.var(axis=1, ddof=1) / 2).sum()) / 3, abs=1e-12)
    assert E.contrast("n1", ("plc", "poe"), ("only", "poe"), 20)["point"] < 0                # ruído somado atrapalha


# ----------------------------------------------------------------------------- fluxo completo
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _setup(tmp_path):
    from test_a5 import _tiny
    from test_experiments_smoke import _project

    paths, base = _project(tmp_path)
    p = copy.deepcopy(REAL)
    p.update({k: base[k] for k in ("seed", "splits", "e1", "e2")})
    p["a3"]["finetune"].update(max_length=32, lr=2e-3, epochs=2, megabatch=4, eval_token_budget=512, max_restarts=1)
    p["a5"]["val_min_group"] = 3
    p["a4"].update(k_grid=[10, 20], k_main=20, n_point_draws=6, n_point_splits=2, n_boot=4)
    p["a6"].update(min_per_class=10, n_boot=4, n_jobs=1)
    p["a8"].update(folds=["s1", "s2", "s3"], k_grid=[10, 20], n_point_draws=6, n_boot=8, draws_per_boot=2, n_jobs=1, chunk=5)
    p["a8"]["matrix"].update(encoders=["bertimbau_base", "xlmr_base"], optional_encoders=["albertina_100m"])
    p["a8"]["adapt"].update(k=[10, 20], n_draws=3, n_eval=60, lr=2e-3, steps=4)
    words = sorted({w for t in pd.read_parquet(paths.corpus)["text"] for w in t.split()})
    tok, make = _tiny(words)
    return paths, p, (lambda _paths, _enc: (tok, make))


def _artifacts(paths, p, emb_dir):
    """Predições "do A5", "do E2/A1", embedding "do A1" (= o da tarefa emb) e sorteios "do A7"."""
    rng = np.random.default_rng(1)
    c = pd.read_parquet(paths.corpus)
    y = (c["label"] == "fake").to_numpy().astype(int)
    score = lambda: 1 / (1 + np.exp(-(0.8 * (2 * y - 1) + rng.normal(size=y.size))))         # noqa: E731
    P = pd.DataFrame({"rid": c["rid"], "source": c["source"], "y": y, "fold": c["source"], "protocol": "LODO",
                      **{f"score_{m}": score() for m in ("erm", "erm_r1", "erm_r2", "rw", "poe", "adv", "dro")}})
    G = P.assign(protocol="RG", fold="0")
    files = artifacts(paths, p)
    for f in files.values():
        f.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([P, G]).to_parquet(paths.root / p["a6"]["predictions"], index=False)
    for d in p["a8"]["linear"]["detectors"].values():
        E = pd.DataFrame({"scenario": "main", "protocol": "LODO", "fold": c["source"], "rid": c["rid"], "score_F1": score()})
        pd.concat([E, E.assign(scenario="S1"), E.assign(protocol="RG")]).to_parquet(paths.root / d["erm"], index=False)
    shutil.copy(emb_dir / "last.npy", paths.root / p["a6"]["control"]["embeddings"])
    shutil.copy(emb_dir / "rids.parquet", paths.root / p["a6"]["control"]["embeddings_index"])
    p7 = copy.deepcopy(p)
    p7["a6"].update(erm_seeds=["erm", "erm_r1", "erm_r2"])
    run_a7(load_sources(paths, p), Cfg7.from_params(p7), 1, 10).to_parquet(paths.root / p["a8"]["a7_draws"], index=False)


def test_a8_end_to_end(tmp_path):
    from provbias.a8.gpu import run_gpu
    from provbias.a8.run import run_analysis, run_linear

    paths, p, loader = _setup(tmp_path)
    out = tmp_path / "gpu"
    kw = {"exploratory": True, "loader": loader, "device": "cpu"}
    n = run_gpu(paths, p, out, only=["emb_bertimbau_base"], **kw)
    assert n["done"] == ["emb_bertimbau_base"] and not n["remaining"]
    _artifacts(paths, p, out / "jobs" / "emb_bertimbau_base")
    p["_a8_out"] = str(tmp_path / "results")

    _, nl = run_linear(paths, p)
    assert set(nl["decisions"]) == {"H10a·L", "H10b·L", "H10c·L"} and nl["checks"]["V2_a7"]["max_abs_diff"] <= 1e-12
    assert nl["members"] == ["tfidf", "bert"] and set(nl["conclusion"]) == {"soma", "mitigacao"}
    H = pd.read_csv(tmp_path / "results" / "l" / "hypotheses.csv")
    assert (H["dp_semente"] == 0).all() and (H["nivel"] == 0.99).all()
    P = pd.read_parquet(paths.processed / "a8" / "exploratory" / "l" / "predictions.parquet")
    assert len(P) == 450 and auroc(P["y"].to_numpy(), P["poe_tfidf"].to_numpy()) > 0.9       # "mentira"/"fato" transferem

    with pytest.raises(RuntimeError, match="faltam"):
        run_analysis(paths, p, out)
    n = run_gpu(paths, p, out, tier="tudo", **kw)
    assert not n["remaining"] and len(n["done"]) == 1 + 3 * (2 * 2 + 2) + 1 + 3
    assert not run_gpu(paths, p, out, tier="tudo", worker="w1", **kw)["done"]                # retomável
    rec = json.loads((out / "jobs" / "xlmr_base_poe_s1_r1" / "job.json").read_text(encoding="utf-8"))
    assert {"preds.parquet", "rep.npy", "adapt.parquet", "adapt_labels.parquet"} == set(rec["sha256"])
    assert set(rec["info"]["prior_fake"]) == {"s2", "s3"}                                    # a fonte nova não entra no treino

    _, ng = run_analysis(paths, p, out)
    assert set(ng["decisions"]) == {"H10a·G", "H10b·G", "H10c·G", "H11·G"} and ng["checks"]["opcionais"] == ["albertina_100m"]
    assert ng["checks"]["V2_a7"]["max_abs_diff"] <= 1e-12 and ng["checks"]["V3_embedding_max_abs_diff"] == 0
    g = tmp_path / "results" / "g"
    r7 = pd.read_csv(g / "r7_adaptation.csv")
    assert set(r7["k"]) == {10, 20} and (r7.loc[r7["receita"] == "ajuste fino continuado", "ajuste_continuado_menos_receita"] == 0).all()
    L, H = pd.read_csv(g / "r1_levels.csv"), pd.read_csv(g / "hypotheses.csv").set_index("hipotese")
    lv = L[(L["membro"] == "média") & (L["k"] == 20)].set_index("receita")["estimativa"]
    assert H.loc["H11·G", "estimativa"] == pytest.approx(lv["treino sobre a representação do PoE"] - lv["só os rótulos"], abs=1e-9)
    assert (H["dp_semente"] > 0).all() and (g / "fig_a8_g.png").exists() and (g / "r8_optional.csv").exists()

    f = out / "jobs" / "xlmr_base_poe_s1_r2" / "preds.parquet"                               # saída adulterada
    q = pd.read_parquet(f)
    q.loc[0, "score"] = 0.5
    q.to_parquet(f, index=False)
    with pytest.raises(RuntimeError, match="corrompido"):
        run_analysis(paths, p, out)


def test_limit_only_in_exploratory_mode_and_gate(tmp_path):
    from provbias.a8.gpu import run_gpu

    paths, p, loader = _setup(tmp_path)
    (paths.root / "projeto").mkdir()
    f = paths.root / "projeto" / "preregistro_A8.yaml"
    pr = {"status": "draft", "studies": ["a8-gpu", "a8-linear"]}
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    with pytest.raises(PreregistrationError, match="congele"):
        require_frozen_a8(paths, p, "a8-gpu")
    pr.update(status="frozen", corpus_sha256=sha256_file(paths.corpus), splits_sha256=sha256_file(paths.splits))
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_a8(paths, p, "a8-gpu") == "confirmatory"
    with pytest.raises(PreregistrationError, match="Artefatos"):
        require_frozen_a8(paths, p, "a8-linear")
    with pytest.raises(PreregistrationError, match="não está"):
        require_frozen_a8(paths, p, "a8-analysis")
    with pytest.raises(ValueError, match="limit"):
        run_gpu(paths, p, tmp_path / "o", limit=10, loader=loader, device="cpu")
    n = run_gpu(paths, p, tmp_path / "o", limit=20, exploratory=True, loader=loader, device="cpu", only=[Job("fit", "xlmr_base", "poe", "s1", 1).id])
    assert len(n["done"]) == 1
    rec = json.loads((tmp_path / "o" / "jobs" / n["done"][0] / "job.json").read_text(encoding="utf-8"))
    assert rec["n_train"] == 20 and rec["n_test"] == 20


def test_a_failing_job_does_not_stop_the_others(tmp_path, monkeypatch):
    from provbias.a8 import gpu

    paths, p, loader = _setup(tmp_path)
    real, ids = gpu.run_job, ["emb_bertimbau_base", "emb_xlmr_base"]

    def flaky(job, *a, **k):
        if job.encoder == "bertimbau_base":
            raise RuntimeError("CUDA out of memory")
        return real(job, *a, **k)

    monkeypatch.setattr(gpu, "run_job", flaky)
    n = gpu.run_gpu(paths, p, tmp_path / "o", exploratory=True, loader=loader, device="cpu", only=ids)
    assert n["done"] == ids[1:] and list(n["failed"]) == n["remaining"] == ids[:1]
    monkeypatch.setattr(gpu, "run_job", real)                                                # a reserva foi liberada
    assert gpu.run_gpu(paths, p, tmp_path / "o", exploratory=True, loader=loader, device="cpu", only=ids)["done"] == ids[:1]
