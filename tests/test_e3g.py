"""Testes da parte G do adendo A10 (artefatos no BERTimbau ajustado). Só dados sintéticos e um BERT minúsculo."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from provbias.a3.common import Job as A3Job
from provbias.a3.common import content_sha256
from provbias.config import load_params
from provbias.e3.texts import build
from provbias.e3g import analysis as AN
from provbias.e3g import common as K
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file

REAL = load_params(Paths.discover())


# ----------------------------------------------------------------------------- matriz e ruído
def test_matrix_of_the_real_params():
    js = K.main_jobs(REAL)
    assert len(js) == len({j.id for j in js}) == 50 and [j.cond for j in js[:10]] == ["orig"] * 10
    assert {j.protocol for j in js} == {"RG", "LODO"} and {j.fold for j in js if j.protocol == "LODO"} == set(REAL["e3"]["sources"])
    pl = K.placebo_jobs(REAL, ["comp", "ent"])
    assert len(pl) == 20 and pl[0].id == "p_comp_0_RG_0" and not {j.id for j in pl} & {j.id for j in js}
    assert [j.id for j in K.inversion_jobs(REAL)][:2] == ["inv_crawlpt_base_orig_r1", "inv_crawlpt_base_comp_r1"]
    t = K.tests_for(js[0], REAL)
    assert len(t) == 16 and "comp+meta+marc+ent" in t and "p_ent_2" in t and K.tests_for(js[-1], REAL) == ["ent", "orig"]
    assert not any(x.startswith("p_") for x in K.tests_for(js[5], REAL))                       # LODO: sem trocas de placebo


def test_seed_sd_uses_the_larger_variance_in_rg_and_shrinks_with_folds():
    rows = [{"protocolo": p, "fonte": s, "semente": r, "medida": q, "valor": v} for p in ("RG", "LODO") for q in ("f1", "auc")
            for i, s in enumerate("ab") for r, v in enumerate([(0.1, 0.2, 0.3), (0.5, 0.6, 0.7)][i])]            # fontes andam juntas
    sd, df = AN.seed_sd(pd.DataFrame(rows), 5)
    assert sd[("LODO", "f1")] == pytest.approx(0.1) and sd[("RG", "f1")] == pytest.approx(np.sqrt(2 * 0.01 / 5)) and df == 4


def test_seed_noise_cancels_within_a_detector_and_adds_up_between_two():
    class C:
        sources = ["a"]
    n = 20000
    C.f1 = {("ft", "RG", "a", c): np.full(n + 1, 0.5) for c in ("orig>orig", "orig>comp", "comp>comp")}
    C.auc = {}
    AN.add_seed_noise(C, {("RG", "f1"): 0.02}, 1000, 7)
    v = {k[3]: x for k, x in C.f1.items()}
    assert all(x[0] == 0.5 for x in v.values()) and np.array_equal(v["orig>orig"], v["orig>comp"])
    assert np.std(v["orig>orig"][1:] - v["comp>comp"][1:]) == pytest.approx(0.02 * np.sqrt(2), rel=0.03)


# ----------------------------------------------------------------------------- projeto sintético
def _setup(tmp_path):
    """O projeto do teste do A9 (3 fontes antigas, 2 novas), com uma marca de plataforma que denuncia a falsa na fonte s1."""
    from provbias.a9.common import a9_paths
    from provbias.e3.common import coverage_path, texts_path
    from test_a5 import _tiny
    from test_a9 import _setup as a9_setup

    paths, p, _, _ = a9_setup(tmp_path)
    p = copy.deepcopy(p)
    p["e3"].update(sources=["s1", "s2", "s3"], n_boot=60, n_boot_auroc=20, min_touched=5)
    p["e3"]["source_id"]["class_map"] = {}
    p["e3g"].update(rg_folds=[0, 1, 2], weights_check_items=20)
    p["a3"]["finetune"].update(epochs=2, lr=4e-3)
    p["e3g"]["inversion"].update(encoder="xlmr_base", reference_replicates=[1, 2])
    for f in (paths.corpus, a9_paths(paths).corpus):
        c = pd.read_parquet(f)
        m = (c["source"] == "s1") & (c["label"] == "fake")
        c.loc[m, "text"] = "compartilhe " + c.loc[m, "text"]
        c.loc[c["rid"].str.endswith("3"), "text"] += " circula nas redes"
        c.to_parquet(f, index=False)
    c = pd.read_parquet(a9_paths(paths).corpus)
    T, cov, _ = build(c[["rid", "source", "label", "text"]], p["e3"]["texts"], int(p["seed"]), frozenset({f"w{i}" for i in range(10, 40)}))
    texts_path(paths).parent.mkdir(parents=True, exist_ok=True)
    T.to_parquet(texts_path(paths), index=False)
    cov.to_parquet(coverage_path(paths), index=False)
    tok, make = _tiny(sorted({w for t in c["text"] for w in t.split()}))
    return paths, p, tok, make


def test_training_reproduces_a3_and_saved_weights_reload(tmp_path):
    from provbias.a3.finetune import fold_data, predict, prepare, train_one
    from provbias.e3g.gpu import run_gpu
    from provbias.e3g.weights import load_detector, score

    paths, p, tok, make = _setup(tmp_path)
    out, kw = tmp_path / "gpu", {"exploratory": True, "loader": lambda *_: (tok, make), "device": "cpu"}
    ids = ["orig_RG_0", "marc_LODO_s1"]
    n = run_gpu(paths, p, out, "principal", only=ids, **kw)
    assert n["done"] == ids and not n["failed"] and run_gpu(paths, p, out, "principal", worker="w1", only=ids, **kw)["skipped"] == ids
    with pytest.raises(RuntimeError, match="50 ajustes"):                                      # a regra do placebo espera todos
        run_gpu(paths, p, out, "placebo", **kw)
    # no texto original, o ajuste é o do A3 (mesma semente, mesma receita)
    base, cfg, j = prepare(paths, p, tok), p["a3"]["finetune"], A3Job("RG", "0", "F1", 0)
    data = {**base, **fold_data(j, base["corpus"], base["splits"], base["pos"], int(p["seed"]))}
    ref = predict(train_one(j, data, cfg, int(p["seed"]), make, "cpu")["model"], base["ids"], data["te"], base["pad_id"], "cpu", cfg)[0]
    P = pd.read_parquet(out / "jobs" / "orig_RG_0" / "preds.parquet")
    assert np.allclose(P["orig>orig"], ref, atol=1e-6) and P["rid"].tolist() == list(data["te_rid"]) and np.std(ref) > 1e-3
    assert list(P.columns[1:]) == [f"orig>{t}" for t in K.tests_for(K.main_jobs(p)[0], p)]
    assert np.load(out / "jobs" / "orig_RG_0" / "rep_marc.npy").shape == (len(P), 32)
    # os pesos relidos dão os mesmos escores nos textos daquela condição, e a cópia corrompida é recusada
    d = out / "pesos" / "marc_LODO_s1"
    model, _, info = load_detector(d, tokenizer=tok)
    q = pd.read_parquet(out / "jobs" / "marc_LODO_s1" / "preds.parquet").set_index("rid")
    T = pd.read_parquet(K.texts_path(paths)).set_index("rid")["marc"].loc[q.index]
    assert np.abs(score(model, tok, info, T.tolist()) - q["marc>marc"].to_numpy()).max() < 5e-3 and info["cond"] == "marc"
    rec = json.loads((out / "jobs" / "marc_LODO_s1" / "job.json").read_text(encoding="utf-8"))
    assert rec["weights"]["salvo"] and rec["weights"]["releitura"]["max_abs_diff"] < 5e-3 and rec["weights"]["sha256"] == sha256_file(d / "weights.safetensors")
    (d / "weights.safetensors").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="corrompidos"):
        load_detector(d, tokenizer=tok)
    # inversão: treino só nas fontes antigas, teste só nas novas; pesos exatos relidos sem diferença
    n = run_gpu(paths, p, out, "inversao", only=["inv_xlmr_base_comp_r1"], weights="fp32", **kw)
    rec = json.loads((out / "jobs" / n["done"][0] / "job.json").read_text(encoding="utf-8"))
    assert rec["n_test"] == 180 and rec["weights"]["releitura"]["max_abs_diff"] == 0.0


def _fabricate(paths, p, out, planted: str):
    """Saídas da GPU sem treinar: ``planted`` carrega 25 pontos de acerto dentro da fonte e nada fora; os outros, nada."""
    from provbias.a9.common import a9_paths
    from provbias.experiments.common import load_inputs

    rng = np.random.default_rng(0)
    corpus, splits = load_inputs(paths)
    c9, s9 = load_inputs(a9_paths(paths))
    n = corpus["source"].size
    y = pd.Series((corpus["label"] == "fake").to_numpy(), index=corpus.index)
    u, v = pd.Series(rng.random(n), index=y.index), pd.Series(rng.random(n), index=y.index)

    def put(j, S, rids):
        d = out / "jobs" / j.id
        d.mkdir(parents=True)
        P = pd.DataFrame({"rid": rids, **{f"{j.cond}>{t}": S(t) for t in K.tests_for(j, p)}})
        P.to_parquet(d / "preds.parquet", index=False)
        files = ["preds.parquet"]
        if j.protocol == "RG":
            src = pd.factorize(corpus["source"].loc[rids])[0]
            np.save(d / f"rep_{j.cond}.npy", (np.eye(3)[src] * (0.0 if j.cond == planted else 2.0) + rng.normal(size=(len(rids), 3))).astype(np.float16))
            files.append(f"rep_{j.cond}.npy")
        rec = {"sha256": {f: sha256_file(d / f) for f in files}, "env": {"device": "cpu"}, "best_epoch": 1, "best_val_macro_f1": 0.9, "degenerate": False,
               "seconds": 60.0, "weights": {"salvo": False}}
        (d / "job.json").write_text(json.dumps(rec), encoding="utf-8")

    for j in [*K.main_jobs(p), *K.placebo_jobs(p, [planted])]:
        rids = splits[(splits["protocol"] == j.protocol) & (splits["fold"].astype(str) == j.fold) & (splits["part"] == "test")]["rid"].to_numpy()

        def S(t, j=j, rids=rids):
            err = 0.05 if j.protocol == "RG" else 0.35                                        # erra os itens de u baixo
            wrong = u.loc[rids] < err
            if planted in (j.cond, t) and j.protocol == "RG":
                wrong |= v.loc[rids] < 0.25
            return np.where(y.loc[rids] ^ wrong, 0.9, 0.1) + 0.05 * v.loc[rids].to_numpy()
        put(j, S, rids)
    new = s9[(s9["protocol"] == "NEW") & (s9["part"] == "test")]["rid"].to_numpy()
    yn = (c9.loc[new, "label"] == "fake").to_numpy()
    for j in K.inversion_jobs(p):
        put(j, lambda t, j=j: np.clip(rng.normal(0.5 + (0.2 if j.cond == planted else -0.2) * (2 * yn - 1), 0.2), 0, 1), new)
    for (q, f, r), path in K.seed_reference(paths, p).items():                               # "A3" e "A5"
        d = pd.read_parquet(out / "jobs" / f"orig_{q}_{f}" / "preds.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"rid": d["rid"], "score": np.where(rng.random(len(d)) < 0.01 * r, 1 - d["orig>orig"], d["orig>orig"])}).to_parquet(path)
    for path in K.inversion_reference(paths, p).values():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"rid": new, "score": rng.random(new.size)}).to_parquet(path)


def test_analysis_finds_the_planted_artifact_and_rejects_the_absent_ones(tmp_path):
    paths, p, _, _ = _setup(tmp_path)
    out = tmp_path / "gpu"
    _fabricate(paths, p, out, "comp")
    assert [j.id for j in K.phase_jobs(paths, p, out, "placebo")] == [j.id for j in K.placebo_jobs(p, ["comp"])]
    w, notes = AN.run_analysis(paths, p, out, tmp_path / "r")                   # H4d: sem itens tocados no texto sintético, as trocas não são calculadas
    assert notes["decisoes"] == {"H4a·G": "suportada", "H4b·G": "refutada", "H4c·G": "refutada", "H4d·G": "inconclusiva"} and notes["H4·G"] == "suportada"
    assert not notes["suspensas"] and notes["checks"]["placebos"] == ["comp"] and all(f.exists() for f in w)
    R = {n: pd.read_csv(tmp_path / "r" / f"{n}.csv") for n in ("sensitivity", "r8_probe", "inversion", "seed_noise")}
    assert set(R["sensitivity"]["sensibilidade"].str[:2]) == {"S1", "S3", "S4"} and (R["seed_noise"]["desvio_por_fonte"] > 0).all()
    pr = R["r8_probe"].set_index("artefato")["queda"]
    assert pr["comprimento"] > 0.3 and pr.drop("comprimento").abs().max() < 0.15
    g = R["inversion"].groupby("treino_e_teste")["auroc"].mean()
    assert g["original"] < 0.3 and g["sem comprimento"] > 0.7
    # placebo ausente e arquivo trocado são recusados
    f = out / "jobs" / "p_comp_0_RG_1" / "job.json"
    keep = f.read_bytes()
    f.unlink()
    with pytest.raises(RuntimeError, match="placebo"):
        AN.run_analysis(paths, p, out, tmp_path / "r")
    f.write_bytes(keep)
    np.save(out / "jobs" / "meta_RG_1" / "rep_meta.npy", np.zeros(3))
    with pytest.raises(RuntimeError, match="corrompido"):
        AN.run_analysis(paths, p, out, tmp_path / "r")


def test_untouched_items_keep_the_original_tokens_and_weights_never_stop_a_job(tmp_path, monkeypatch):
    from provbias.a3.finetune import prepare
    from provbias.e3g import gpu as G

    paths, p, tok, make = _setup(tmp_path)
    base = prepare(paths, p, tok)
    X = G.Ids(paths, base, tok, 32)
    cov = pd.read_parquet(K.coverage_path(paths)).set_index("rid").loc[base["rids"]]
    for c in ("meta", "marc", "p_marc_0"):
        same = np.array([a == b for a, b in zip(X["orig"], X[c], strict=True)])
        assert same[~cov[f"{c}|touched"].to_numpy()].all() and not same[cov[f"{c}|touched"].to_numpy()].all()
    kw = {"exploratory": True, "loader": lambda *_: (tok, make), "device": "cpu", "limit": 24}
    monkeypatch.setattr(G, "save_weights", lambda *a, **k: (_ for _ in ()).throw(OSError("disco cheio")))
    n = G.run_gpu(paths, p, tmp_path / "o", "placebo", only=["p_comp_0_RG_0"], **kw)
    rec = json.loads((tmp_path / "o" / "jobs" / "p_comp_0_RG_0" / "job.json").read_text(encoding="utf-8"))
    assert n["done"] == ["p_comp_0_RG_0"] and rec["weights"] == {"salvo": False, "motivo": "OSError: disco cheio"} and rec["n_train"] <= 30
    with pytest.raises(ValueError, match="limit"):
        monkeypatch.setattr(G, "require_frozen_e3g", lambda *a, **k: "confirmatory")
        G.run_gpu(paths, p, tmp_path / "o", limit=24, loader=kw["loader"], device="cpu")


def test_gate_checks_rebuilt_texts_on_the_gpu(tmp_path):
    paths, p, _, _ = _setup(tmp_path)
    with pytest.raises(PreregistrationError, match="não existe"):
        K.require_frozen_e3g(paths, p, "e3g-gpu")
    conds = K.used_conditions(p)
    pr = {"status": "frozen", "studies": ["e3g-gpu"], "content_sha256": {n: content_sha256(f, k) for n, (f, k) in K.data_files(paths).items()},
          "texts_sha256": K.texts_sha256(paths, conds)}
    K.addendum_file(paths).parent.mkdir(parents=True, exist_ok=True)
    K.addendum_file(paths).write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert K.require_frozen_e3g(paths, p, "e3g-gpu") == "confirmatory"
    with pytest.raises(PreregistrationError, match="não está"):
        K.require_frozen_e3g(paths, p, "e3g-analysis")
    T = pd.read_parquet(K.texts_path(paths))
    T.loc[5, "meta"] += " x"
    T.to_parquet(K.texts_path(paths), index=False)
    with pytest.raises(PreregistrationError, match=r"\['meta'\]"):
        K.require_frozen_e3g(paths, p, "e3g-gpu")
