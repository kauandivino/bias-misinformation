"""Adendo A1 de ponta a ponta num projeto sintético: E1/E2 da família de embeddings, avaliador
congelado de hipóteses reutilizado via ``FamilyPaths``, comparação pareada com o TF-IDF e portão."""

import numpy as np
import pandas as pd
import pytest
import yaml

from provbias.encoders.common import FamilyPaths, embedding_files, require_frozen_addendum
from provbias.encoders.compare import run_compare
from provbias.encoders.e1 import run_e1_family
from provbias.encoders.e2 import run_e2_family
from provbias.encoders.models import EmbPermutedWithinSource
from provbias.experiments.e1_identifiability import run_e1
from provbias.experiments.e2_dependence import run_e2
from provbias.experiments.gate import PreregistrationError
from provbias.experiments.hypotheses import evaluate_e1, evaluate_e2
from provbias.models.baselines import PermutedWithinSource
from provbias.utils.hashing import sha256_file
from test_experiments_smoke import _project

REP = "toy"


def _embeddings(paths, levels=("L0", "L4")):
    corpus = pd.read_parquet(paths.corpus)
    rng = np.random.default_rng(1)
    src = pd.get_dummies(corpus["source"]).to_numpy(float)
    lab = (corpus["label"] == "fake").to_numpy(float)[:, None]
    d = paths.processed / "embeddings" / REP
    d.mkdir(parents=True)
    for lv in levels:
        x = np.hstack([2 * src, 0.8 * lab, rng.normal(size=(len(corpus), 12))]).astype(np.float32)
        np.save(d / f"{lv}.npy", x)
        np.save(d / f"{lv}_layers.npy", np.stack([x, x], axis=1).astype(np.float16))  # subproduto (E4)
        pd.DataFrame({"rid": corpus["rid"], "n_tokens": 20, "truncated": False}).to_parquet(
            d / f"{lv}_index.parquet", index=False)


def _a1_params(params):
    return {**params, "a1": {
        "representation": REP,
        "e1": {"protocol": "RG", "estimator": "svm", "c_grid": [0.1, 1.0], "class_map": params["e1"]["class_map"],
               "tasks": params["e1"]["tasks"]},
        "e2": {"level": "L0", "protocols": ["R", "RG", "LODO", "WP"], "models": ["B0", "B1", "B2", "B3", "B4", "F1"],
               "c_grid": [0.1, 1.0], "n_boot": 50, "provenance_baselines": ["B1", "B2", "B4"], "scenarios": ["S1"],
               "sensitivity": {"protocols": ["RG", "LODO"], "models": ["B0", "B1", "B4", "F1"]}},
        "compare": {"n_boot": 50}}}


@pytest.fixture
def project(tmp_path):
    paths, params = _project(tmp_path)
    _embeddings(paths)
    return paths, _a1_params(params)


def test_family_end_to_end_and_compare(project):
    paths, params = project
    fp = FamilyPaths(paths.root, rep=REP)
    run_e1(paths, params)            # referência TF-IDF (results/e1)
    run_e2(paths, params)            # referência TF-IDF (predições e2.parquet)

    run_e1_family(paths, params)
    s = pd.read_csv(fp.results_for("e1") / "e1_summary.csv")
    assert s.query("task == 'prov5' and variant == 'all' and level == 'L0'")["macro_f1_mean"].iloc[0] > 0.9
    _, h1 = evaluate_e1(fp, params)
    assert set(h1["decisions"]) == {"H1A", "H1B", "H1C", "H1D", "H1E"}
    assert (paths.root / "results" / "encoders" / REP / "e1" / "hypotheses_e1.csv").exists()

    run_e2_family(paths, params)
    _, h2 = evaluate_e2(fp, params)
    assert set(h2["decisions"]) == {"H2", "H3A", "H3B", "H3C"}
    pe = pd.read_parquet(paths.processed / "encoders" / REP / "predictions" / "e2.parquet")
    pt = pd.read_parquet(paths.processed / "predictions" / "e2.parquet")
    m = pt.merge(pe, on=["protocol", "fold", "rid"], suffixes=("_t", "_e"))
    assert len(m) == len(pt) == len(pe)
    for b in ("B0", "B1", "B3"):  # independentes da representação: idênticos por construção
        np.testing.assert_array_equal(m[f"score_{b}_t"], m[f"score_{b}_e"])

    run_e2_family(paths, params, scenario="S1")
    with pytest.raises(ValueError):
        run_e2_family(paths, params, scenario="S5")

    _, summary = run_compare(paths, params)
    assert set(summary["psr_b4_auroc"]) == {"tfidf", "emb", "diff", "ci"}
    e1c = pd.read_csv(fp.results_for("compare") / "compare_e1.csv")
    assert (e1c["folds"] == 3).all()

    # consistência: mesmas chaves, B0/B1/B3 idênticos e mesmos IC (mesmas reamostras) em todo cenário
    from provbias.checks.a1_consistency import run_consistency

    run_e2(paths, params, scenario="S1")
    _, notes = run_consistency(paths, params)
    assert notes["ok"]
    c = pd.read_csv(fp.results_for("consistency") / "consistency_e2.csv")
    assert set(c["scenario"]) == {"main", "S1"} and c["ok"].all()
    # a base intocada do TF-IDF continua onde estava
    assert (paths.root / "results" / "e1" / "e1_by_fold.csv").exists()


def test_b4_same_permutation_as_tfidf(project):
    paths, params = project
    from provbias.encoders.embed import EmbeddingStore
    from provbias.experiments.common import iter_folds, load_inputs

    corpus, splits = load_inputs(paths)
    _, tr, va, _ = next(iter_folds(corpus, splits, "RG"))
    t = PermutedWithinSource(seed=11).fit(tr, va)
    e = EmbPermutedWithinSource(store=EmbeddingStore(paths, REP), c_grid=(1.0,), seed=11).fit(tr, va)
    rng = np.random.default_rng(11)  # reconstrói a sequência do B4 original
    from provbias.eval.permutation import permute_within
    y_tr = permute_within(tr["label"].to_numpy(), tr["source"].to_numpy(), rng)
    np.testing.assert_array_equal(e.y_train_, y_tr)
    assert t.model_ is not None


def test_addendum_gate(project):
    paths, params = project
    (paths.root / "projeto").mkdir()
    files = embedding_files(paths, REP)
    # só as matrizes e os índices usados pela análise; as médias por camada (E4) ficam de fora
    assert [f.name for f in files] == ["L0.npy", "L0_index.parquet", "L4.npy", "L4_index.parquet"]
    emb = {f.name: sha256_file(f) for f in files}
    pr = {"status": "draft", "studies": ["a1-e1", "a1-e2", "a1-compare"],
          "corpus_sha256": sha256_file(paths.corpus), "splits_sha256": sha256_file(paths.splits),
          "embeddings_sha256": emb}
    f = paths.root / "projeto" / "preregistro_A1.yaml"
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    with pytest.raises(PreregistrationError):
        require_frozen_addendum(paths, "A1", "a1-e1", REP)
    assert require_frozen_addendum(paths, "A1", "a1-e1", REP, allow_exploratory=True) == "exploratory"
    pr["status"] = "frozen"
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_addendum(paths, "A1", "a1-e1", REP) == "confirmatory"
    with pytest.raises(PreregistrationError):
        require_frozen_addendum(paths, "A1", "e9", REP)
    x = np.load(paths.processed / "embeddings" / REP / "L0.npy")
    x[0, 0] += 1e-3  # embeddings alterados depois do congelamento
    np.save(paths.processed / "embeddings" / REP / "L0.npy", x)
    with pytest.raises(PreregistrationError):
        require_frozen_addendum(paths, "A1", "a1-e1", REP)
