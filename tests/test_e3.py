"""Testes do adendo A10 (Estudo 3). Só dados sintéticos."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from provbias.config import load_params
from provbias.e3 import analysis as AN
from provbias.e3 import texts as X
from provbias.e3.common import (
    SINGLES,
    artifacts,
    col,
    placebos,
    require_frozen_e3,
    test_conditions,
    train_conditions,
)
from provbias.e3.fit import CondStore, merge, tfidf_task
from provbias.eval import fast_bootstrap as FB
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file

test_conditions.__test__ = False                   # é função do projeto, não um teste
REAL = load_params(Paths.discover())
E = REAL["e3"]
GAZ = frozenset({"lula", "brasil"})


# ----------------------------------------------------------------------------- textos
def test_fold_keeps_one_char_per_char_and_masks_are_disjoint():
    t = X.nfc("É FALSO que o Lula disse “não”… veja @fulano em https://x.com/a 😀 *URGENTE* em 12 de março de 2018 (...) [grifo] #Brasil?")
    assert len(X.fold(t)) == len(t) and "e falso que o lula" in X.fold(t)
    m = X.masks(t, GAZ)
    assert (sum(v.astype(int) for v in m.values()) <= 1).all()
    got = {k: X.delete(t, v) for k, v in m.items()}
    assert "FALSO" not in got["meta"] and "(...)" not in got["meta"] and "grifo" not in got["meta"] and not got["meta"].endswith("?")
    assert not any(w in got["marc"] for w in ("veja", "@", "http", "😀", "*", "URGENTE", "#")) and "Brasil" in got["marc"]
    assert not any(w in got["ent"] for w in ("Lula", "março", "2018", "Brasil")) and "URGENTE" in got["ent"]


def test_gazetteer_uses_case_in_the_middle_of_sentences():
    t = ["Hoje o Silva falou com a casa." for _ in range(6)] + ["GRITO DO SILVA NA CASA"] * 9 + ["A casa do Silva. Casa nova."] * 3
    g = X.gazetteer(t)
    assert "silva" in g and "casa" not in g


def test_placebo_removes_the_same_dose_outside_the_artifact():
    t = "um dois veja tres quatro compartilhe cinco seis urgente sete oito nove dez"
    m = X.masks(t, GAZ)["marc"]
    n = X.n_words(X.delete(t, m))
    for s in range(20):
        p = X.placebo_delete(t, m, np.random.default_rng(s))
        assert X.n_words(p) == n and all(w in p for w in ("veja", "compartilhe", "urgente"))
    assert X.placebo_delete(t, np.zeros(len(t), bool), np.random.default_rng(0)) == t


def test_ordered_cut_matches_the_total_and_keeps_the_order():
    n = np.random.default_rng(0).integers(1, 900, 3000)
    k = X.ordered_cut(n, 12)
    assert abs(k.sum() / np.minimum(n, 12).sum() - 1) < 0.02 and (k <= n).all() and k.min() >= 1
    o = np.argsort(n)
    assert (np.diff(k[o]) >= 0).all() and k.max() > 1.3 * np.median(k)


def test_build_covers_all_conditions_and_ignores_labels_except_in_the_plant():
    c = pd.DataFrame({"rid": ["a", "b", "c", "d"], "source": ["s", "s", "t", "t"], "label": ["fake", "true"] * 2,
                      "text": ["veja o texto " * 9, "Lula falou hoje", "é falso que chove", "nada demais aqui"]})
    T, cov, _ = X.build(c, E["texts"], 1, GAZ)
    U, _, _ = X.build(c.assign(label=c["label"].to_numpy()[::-1]), E["texts"], 1, GAZ)
    assert set(train_conditions(E)) == set(T.columns) - {"rid"}
    pd.testing.assert_frame_equal(T.drop(columns="plant"), U.drop(columns="plant"))
    assert T["orig"].tolist() == c["text"].tolist() and (cov["comp|words"] <= 12).all()
    assert cov.set_index("rid").loc["d", "meta|touched"] == False and cov.set_index("rid").loc["c", "meta|touched"] == True  # noqa: E712
    assert T.loc[0, "comp+marc"] == "o texto " * 5 + "o texto"


# ----------------------------------------------------------------------------- estatística
def test_macro_f1_reps_equals_the_reference():
    rng = np.random.default_rng(0)
    y, S = rng.integers(0, 2, 200), rng.random((200, 3))
    W = FB.stratified_weights(y, 20, 1)
    R = AN.macro_f1_reps(y, S >= 0.5, W)
    for j in range(3):
        np.testing.assert_allclose(R[:, j], FB.metric_replicates("macro_f1", y, S[:, j], W))


@pytest.mark.parametrize(("did", "gap", "flip", "spec", "want"), [
    (0.06, 0.05, 0.2, 0.04, "suportada"), (0.01, 0.05, 0.2, 0.04, "refutada"), (0.06, -0.05, 0.2, 0.04, "refutada"),
    (0.06, 0.05, 0.02, 0.04, "refutada"), (0.06, 0.05, 0.2, -0.04, "refutada"), (0.031, 0.001, 0.2, 0.04, "inconclusiva"),
    (0.06, 0.05, 0.2, None, "inconclusiva")])
def test_decision_rule(did, gap, flip, spec, want):
    z = np.r_[0, np.random.default_rng(0).normal(0, 0.004, 4000)]
    q = {k: None if v is None else v + z for k, v in zip(("delta_id", "gap_reduction", "flip", "specific", "specific_gap"), (did, gap, flip, spec, spec), strict=True)}
    assert AN.decide(q, E["criteria"], 0.99375)[0] == want


def test_pure_noise_meets_the_original_criteria_but_not_the_placebo_ones(tmp_path):
    """O motivo do placebo: perder informação ao acaso já derruba o desempenho e encurta a distância."""
    rng, n = np.random.default_rng(1), 6000
    y = rng.integers(0, 2, n)
    it = pd.DataFrame({"rid": [str(i) for i in range(n)], "source": "s", "label": np.where(y == 1, "fake", "true")})
    base = {"RG": y + rng.normal(0.0, 0.45, n), "LODO": y * 0.35 + 0.4 + rng.normal(0, 0.45, n)}
    noisy = lambda v: v + rng.normal(0, 0.45, n)                                # noqa: E731
    P = {p: pd.DataFrame({"rid": it["rid"], "orig>orig": v, "orig>ent": noisy(v), "ent>ent": noisy(v), "p_ent_0>p_ent_0": noisy(v)}) for p, v in base.items()}
    cov = pd.DataFrame({"rid": it["rid"], "ent|touched_words": True})
    q = AN.quantities(AN.Cells({"tfidf": P}, it, cov, ["s"], 400, 0), "ent", ["tfidf"])
    assert q["delta_id"][0] > 0.03 and q["gap_reduction"][0] > 0.02 and q["flip"][0] > 0.1
    assert AN.decide({**q, "specific": q["delta_id"], "specific_gap": q["gap_reduction"]}, E["criteria"], 0.99375)[0] == "suportada"
    assert AN.decide(q, E["criteria"], 0.99375)[0] != "suportada"


def test_shapley_adds_up_and_splits_the_interaction():
    v = {"": 0.0, **{s: float(len(s.split("+"))) + (0.6 if "comp" in s and "ent" in s else 0.0) for s in X.subsets()}}
    s = AN.shapley(v)
    assert sum(s.values()) == pytest.approx(v[X.ALL]) and s["comp"] == pytest.approx(1.3) and s["meta"] == pytest.approx(1.0)


def test_length_matching_removes_a_pure_length_signal():
    rng = np.random.default_rng(0)
    n = rng.integers(5, 400, 4000)
    y = (rng.random(4000) < n / 400).astype(int)
    one = np.ones((1, 4000))
    assert FB.point("auroc", y, n.astype(float)) > 0.75 and AN.matched_auroc_reps(y, n.astype(float), AN.strata(n), one)[0] < 0.56


# ----------------------------------------------------------------------------- o método acha o que foi plantado, e só isso
def _world(tmp_path, n=360):
    """Três fontes. "repasse"/"divulgue" marca as falsas em cada fonte com sinal trocado entre fontes: atalho de proveniência."""
    rng = np.random.default_rng(3)
    vocab, rows = [f"w{i:03d}" for i in range(300)], []
    for s, (w_f, w_t) in {"s1": ("repasse", "divulgue"), "s2": ("divulgue", "repasse"), "s3": ("urgente", "assista")}.items():
        for i in range(n):
            y = "fake" if i % 2 else "true"
            ws = list(rng.choice(vocab, 25)) + (["sinal"] if (rng.random() < (0.75 if y == "fake" else 0.35)) else [])
            if rng.random() < 0.9:
                ws.insert(int(rng.integers(0, 8)), w_f if y == "fake" else w_t)
            rows.append((f"{s}:{i}", s, y, " ".join(ws + ["checagem"] * (rng.random() < 0.3))))
    c = pd.DataFrame(rows, columns=["rid", "source", "label", "text"])
    T, cov, _ = X.build(c, {**E["texts"], "placebo_draws": 2}, 7, GAZ)
    T.to_parquet(tmp_path / "t.parquet")
    f, k = c.drop(columns="text"), np.arange(len(c)) % n // 2 % 3
    F = [("RG", str(j), f[(k != j) & (np.arange(len(c)) % 10 > 1)], f[(k != j) & (np.arange(len(c)) % 10 <= 1)], f[k == j]) for j in range(3)]
    for s in ("s1", "s2", "s3"):
        o = f[f["source"] != s].reset_index(drop=True)
        F.append(("LODO", s, o[o.index % 10 > 1], o[o.index % 10 <= 1], f[f["source"] == s]))
    return c, cov, F


def test_planted_artifact_is_found_and_absent_ones_are_not(tmp_path):
    c, cov, F = _world(tmp_path)
    e = {**E, "texts": {**E["texts"], "placebo_draws": 2}, "sources": ["s1", "s2", "s3"]}
    conds = ["orig", "meta", "marc", "ent", *[p for a in ("meta", "marc", "ent") for p in placebos(a, 2)]]
    R = [tfidf_task(tmp_path / "t.parquet", t, conds if t == "orig" else [t, "orig"], f, E["detectors"]["tfidf"], 0) for t in conds for f in F]
    P = {k: merge([p for q, p, _ in R if q == k]) for k in ("RG", "LODO")}
    A = merge([a for *_, a in R if a is not None])
    assert len(P["RG"]) == len(c) and A["marc|mass"].mean() > 2 * A["marc|share"].mean()
    C = AN.Cells({"tfidf": P}, c, cov, e["sources"], 400, 0)
    lv = 0.99375
    d = {a: AN.decide(AN.quantities(C, a, ["tfidf"]), E["criteria"], lv)[0] for a in ("meta", "marc", "ent")}
    q = AN.quantities(C, "marc", ["tfidf"])
    assert d["marc"] == "suportada" and q["delta_id"][0] > 0.08 and q["specific"][0] > 0.08 and q["specific_gap"][0] > 0.05
    assert d["meta"] != "suportada" and d["ent"] == "refutada" and abs(AN.quantities(C, "ent", ["tfidf"])["delta_id"][0]) < 1e-9
    drop = AN.id_drop({"tfidf": P["RG"].assign(**{col("comp", "comp"): P["RG"]["orig>orig"]})}, c, e["sources"])
    assert drop["marc"] == pytest.approx(q["delta_id"][0]) and drop["comp"] == 0


# ----------------------------------------------------------------------------- execução
def test_conditions_and_no_plant_in_the_held_out_source():
    tr = train_conditions(E)
    assert len(tr) == len(set(tr)) == 1 + 15 + 10 + 4 + 1
    assert test_conditions("plant", E, "LODO") == ["orig"] and set(SINGLES) < set(test_conditions("orig", E, "RG"))


def test_cond_store_only_replaces_changed_items(tmp_path):
    class Base:
        def rows(self, level, rids):
            assert level == "L0"
            return np.array([[float(r[1:])] * 2 for r in rids], dtype=np.float32)

    np.save(tmp_path / "meta.npy", np.array([[20, 20], [10, 10]], dtype=np.float32))
    pd.DataFrame({"rid": ["r2", "r1"]}).to_parquet(tmp_path / "meta_index.parquet")
    s = CondStore(Base(), tmp_path)
    r = np.array(["r1", "r3", "r2"], dtype=object)
    assert s.rows("meta", r)[:, 0].tolist() == [10, 3, 20] and s.rows("orig", r)[:, 0].tolist() == [1, 3, 2]


def test_gate_blocks_unfrozen_and_changed_inputs(tmp_path):
    p, prm = Paths(tmp_path), copy.deepcopy(REAL)
    (tmp_path / "projeto").mkdir()
    y = tmp_path / "projeto" / "preregistro_A10.yaml"
    with pytest.raises(PreregistrationError, match="não existe"):
        require_frozen_e3(p, prm, "e3-tfidf")
    h = {}
    for k, f in artifacts(p, prm).items():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(k)
        h[k] = sha256_file(f)
    y.write_text(yaml.safe_dump({"status": "draft", "studies": ["e3-tfidf"], "artifacts_sha256": h}))
    with pytest.raises(PreregistrationError, match="congele"):
        require_frozen_e3(p, prm, "e3-tfidf")
    y.write_text(yaml.safe_dump({"status": "frozen", "studies": ["e3-tfidf"], "artifacts_sha256": h}))
    assert require_frozen_e3(p, prm, "e3-tfidf") == "confirmatory"
    with pytest.raises(PreregistrationError, match="não está entre"):
        require_frozen_e3(p, prm, "e3-gpu")
    next(iter(artifacts(p, prm).values())).write_text("outro")
    with pytest.raises(PreregistrationError, match="difere"):
        require_frozen_e3(p, prm, "e3-tfidf")
