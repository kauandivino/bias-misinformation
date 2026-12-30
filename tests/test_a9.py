"""Testes do adendo A9 (soma de escores em fontes novas). Só dados sintéticos e um BERT minúsculo."""

from __future__ import annotations

import copy
import gzip
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from provbias.a8.engine import Cfg, Det, PartSource, run_chunk
from provbias.a8.report import Store
from provbias.a9 import data as A
from provbias.a9 import report as R
from provbias.a9.common import a9_paths, artifacts, jobs, require_frozen_a9
from provbias.config import load_params
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file

REAL = load_params(Paths.discover())


def test_matrix_of_the_real_params():
    js = jobs(REAL["a9"])
    fits = [j for j in js if j.kind == "fit"]
    assert (len(js), len(fits)) == (21, 18) and [j.kind for j in js[:3]] == ["emb"] * 3
    assert {(j.protocol, j.fold, j.adapt) for j in fits} == {("NEW", "new", False)}
    assert [(j.method, j.replicate) for j in fits[:6]] == [("poe", 1)] * 3 + [("erm", 1)] * 3
    assert {s for g in REAL["a9"]["groups"].values() for s in g} == set(A.NEW_SOURCES)


# ----------------------------------------------------------------------------- leitura e auditoria
def test_loaders_apply_the_authors_label_rules(tmp_path):
    w = pd.DataFrame({"Mensagem": list("abcd"), "av1_desinfo": [1, 1, 1, 0], "av2_desinfo": [1, 1, 1, 0], "av3_desinfo": [1, 1, 0, 0],
                      "av4_desinfo": [1, 0, 0, 1], "date": ["2021-07-01 10:00:00", None, "x", "2021-07-02"]})
    w.to_csv(tmp_path / "w.csv", index=False)
    d = A.load_whavax(tmp_path / "w.csv")
    assert d["label"].tolist() == ["fake", "fake", "true", "true"] and d["weak_label"].tolist() == [False, False, True, False]
    assert d["date"].tolist()[0] == "2021-07-01"
    r = {"id": "1", "subconjunto_pareado": True, "split": "teste", "veredito": "FALSO", "verificacao_viral": "conferido", "texto_entrada": "t",
         "data_publicacao": "2025-01-02T00:00", **dict.fromkeys(A.BRACE_FLAGS, False)}
    bad = [{**r, k: v} for k, v in (("split", "treino"), ("subconjunto_pareado", False), ("verificacao_viral", "falhou"), ("entrada_com_veredito", True),
                                    ("veredito", "NAO_E_CHECAGEM"))]
    with gzip.open(tmp_path / "b.gz", "wt", encoding="utf-8") as f:
        f.write("\n".join(map(json.dumps, [r, {**r, "id": "2", "veredito": "VERDADEIRO", "verificacao_viral": None}, *bad])))
    b = A.load_brace(tmp_path / "b.gz")
    assert b["rid"].tolist() == ["brace_br:1", "brace_br:2"] and b["label"].tolist() == ["fake", "true"]


def _text(rng, n=30):
    return " ".join("".join(rng.choice(list("abcdefghijklmnop"), 6)) for _ in range(n))


def _new(rows):
    d = pd.DataFrame(rows, columns=["source", "label", "text"])
    f = [A._frame(s, range(len(g)), g["label"], g["text"], "social_post") for s, g in d.groupby("source", sort=False)]
    x = pd.concat(f, ignore_index=True)
    x["text"] = x["text"].astype("string")
    return pd.concat([A.conform(x), x["weak_label"].astype(bool)], axis=1)


def test_audit_drops_and_purges_and_the_split_has_no_leak():
    rng = np.random.default_rng(0)
    T = [_text(rng) for _ in range(60)]
    old = A.conform(pd.concat([A._frame("o1", range(20), ["fake", "true"] * 10, T[:20], "news_article"),
                               A._frame("o2", range(20), ["fake", "true"] * 10, T[20:40], "news_article")], ignore_index=True))
    old = old.assign(n_tokens_norm=30, cluster_id=[f"c{i}" for i in range(40)])
    old.loc[6, "cluster_id"] = "c5"                                                          # 5 e 6: mesmo grupo no E0
    near = T[5].rsplit(" ", 1)[0] + " zzz"                                                   # quase-duplicata do item antigo 5
    new = _new([("n1", "fake", near), ("n1", "true", T[41]), ("n1", "true", T[41] + "!!"), ("n1", "fake", "curto demais"),
                ("n1", "fake", T[42]), ("n2", "true", T[42]), ("n2", "true", T[43]), ("n2", "fake", T[30].upper()), ("n2", "fake", T[44])])
    c, funnel = A.audit_new(old, new, REAL)
    n = c[c["role"] == "new"]
    assert n["drop_reason"].fillna("").tolist() == ["", "", "dup_within_source", "too_short", "label_conflict_exact", "label_conflict_exact", "", "", ""]
    assert set(c.loc[c["purged"], "rid"]) == {"o1:5", "o1:6", "o2:10"}                       # o grupo inteiro sai do treino
    f = funnel.set_index("fonte")
    assert f.loc["n1", ["usados", "parecidos_com_o_treino", "itens_retirados_do_treino"]].tolist() == [2, 1, 2]
    s = A.make_splits(c, REAL)
    assert A.check(c, s) == {"n_train": (s["part"] == "train").sum(), "n_val": (s["part"] == "val").sum(), "n_test": 5}
    assert not set(s["rid"]) & {"o1:5", "o1:6", "o2:10"} and len(s) == 37 + 5
    with pytest.raises(RuntimeError, match="compartilhado"):
        A.check(c, pd.concat([s, pd.DataFrame([{"protocol": "NEW", "fold": "new", "rid": "o1:5", "part": "train"}])], ignore_index=True))


# ----------------------------------------------------------------------------- estatística
def test_seed_noise_is_shared_across_the_new_sources():
    def src(i):
        rng = np.random.default_rng(i)
        y = (rng.random(150) < 0.5).astype(int)
        X = ((rng.normal(size=(150, 12)) + 0.4 * y[:, None]) / np.sqrt(12)).astype(np.float32)
        p = lambda: 1 / (1 + np.exp(-(0.7 * (2 * y - 1) + rng.normal(size=150))))            # noqa: E731
        return PartSource(f"s{i}", y, np.arange(150), {"loc": X}, [Det("m", me, r, "loc", p()) for me in ("poe", "erm") for r in (1, 2, 3)])

    S = [src(i) for i in range(3)]
    cfg = Cfg((20,), 20, 8, 6, 2, tuple(np.logspace(-2, 2, 5)), 7)
    D = pd.concat([run_chunk(s, cfg, k, 0, n) for s in S for k, n in (("point", 8), ("boot", 6))], ignore_index=True)
    E = R.Est9(Store(D), [s.name for s in S], S[0].dets, 7, "g")
    c = E.contrast("x", ("det", "poe"), ("det", "erm"), 20, "auc")
    P = D[D["kind"] == "point"].groupby(["source", "model"])["auc"].mean().unstack()
    d = np.array([(P[f"det|m_poe_r{r}"] - P[f"det|m_erm_r{r}"]).mean() for r in (1, 2, 3)])  # média das fontes, por semente
    assert c["point"] == pytest.approx(d.mean(), abs=1e-12) and c["sd_seed"] == pytest.approx(d.std(ddof=1) / np.sqrt(3), abs=1e-12)


# ----------------------------------------------------------------------------- fluxo completo
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _setup(tmp_path):
    from test_a5 import _tiny
    from test_experiments_smoke import _project

    paths, base = _project(tmp_path)
    p = copy.deepcopy(REAL)
    p.update({k: base[k] for k in ("seed", "splits", "e1", "e2")})
    p["a3"]["finetune"].update(max_length=32, lr=2e-3, epochs=1, megabatch=4, eval_token_budget=512, max_restarts=0)
    p["a5"]["val_min_group"] = 3
    p["encoders"]["bertimbau_base"].update(max_length=32, batch_tokens=512, chunk_tokens=4000)
    p["a9"].update(k_grid=[10, 20], n_point_draws=5, n_boot=6, draws_per_boot=2, n_jobs=1, chunk=5,
                   groups={"same_origin": ["whavax"], "different_origin": ["brace_br"]})
    p["a9"]["matrix"].update(encoders=["bertimbau_base", "xlmr_base"], replicates=[1, 2])
    p["a9"]["linear"]["check_fold"] = "s1"
    old = pd.read_parquet(paths.corpus)
    rng, rows = np.random.default_rng(3), []
    for s in ("whavax", "brace_br"):
        for i in range(90):
            lab = "fake" if i % 2 else "true"
            rows.append((s, lab, " ".join([*rng.choice([f"w{j}" for j in range(200)], 20), f"i{s}{i}", "mentira" if lab == "fake" else "fato"])))
    new = _new(rows)
    new.loc[:3, "weak_label"] = True
    full = A.conform(old.assign(orig_order=range(len(old)))[["rid", "source", "label", "text", "orig_order"]])
    c, _ = A.audit_new(full.assign(n_tokens_norm=22, cluster_id=old["cluster_id"].to_numpy()), new, p)
    p9 = a9_paths(paths)
    p9.corpus.parent.mkdir(parents=True)
    c.to_parquet(p9.corpus, index=False)
    s = A.make_splits(c, p)
    A.check(c, s)
    s.to_parquet(p9.splits, index=False)
    tok, make = _tiny(sorted({w for t in c["text"] for w in t.split()}))
    return paths, p, tok, make


def test_a9_end_to_end(tmp_path):
    from provbias.a8.linear import predictions as a8_predictions
    from provbias.a9.gpu import run_gpu
    from provbias.a9.linear import run_embed
    from provbias.a9.run import run_analysis, run_linear
    from provbias.encoders.embed import embed_level, embeddings_dir, level_texts

    paths, p, tok, make = _setup(tmp_path)
    enc = make().eval()
    cfg = {**p["encoders"]["bertimbau_base"], "store_layers": False}
    embed_level(tok, enc, level_texts(paths, p, "L0"), embeddings_dir(paths, "bertimbau_base"), "L0", cfg)     # "A1"
    _, n = run_embed(paths, p, loader=lambda *_: (tok, enc))
    assert n["n"] == 180
    # "E2", "A1" e "A8": predições ERM refeitas pelos mesmos modelos, para a verificação V2
    from provbias.a9.linear import fit_fold
    from provbias.encoders.embed import EmbeddingStore
    from provbias.experiments.common import iter_folds, load_inputs

    corpus, splits = load_inputs(paths)
    store, erm = EmbeddingStore(paths, "bertimbau_base"), []
    for fold, tr, va, te in iter_folds(corpus, splits, "LODO"):
        erm.append(fit_fold(tr, va, te, store, p["a9"]["linear"])[0].assign(fold=fold))
    erm = pd.concat(erm)
    p["a8"]["folds"] = ["s1", "s2", "s3"]
    for m, d in p["a8"]["linear"]["detectors"].items():
        f = paths.root / d["erm"]
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"scenario": "main", "protocol": "LODO", "rid": erm["rid"], "score_F1": erm[f"erm_{m}"]}).to_parquet(f, index=False)
    f = paths.root / p["a9"]["linear"]["check_predictions"]
    f.parent.mkdir(parents=True, exist_ok=True)
    a8_predictions(paths, p)[0].to_parquet(f, index=False)

    p["_a9_out"] = str(tmp_path / "results")
    _, nl = run_linear(paths, p)
    assert set(nl["decisions"]) == {"H12a·L", "H12b·L", "H12c·L"} and nl["checks"]["V2_ajuste_linear"]["max_abs_diff"] < 1e-6
    out = tmp_path / "results" / "l"
    H = pd.read_csv(out / "hypotheses.csv")
    assert (H["dp_semente"] == 0).all() and (H["nivel"] == 0.9875).all()
    S = pd.read_csv(out / "sensitivity.csv")
    assert {x[:2] for x in S["sensibilidade"]} == {"S1", "S2", "S3", "S4", "S5", "S6"} and (out / "fig_a9_l.png").exists()
    q = pd.read_csv(out / "r7_detectors.csv").set_index(["modelo", "metodo", "fonte"])["auroc"]
    assert q[("TF-IDF", "poe", "média")] > 0.9                                               # "mentira"/"fato" transferem

    gpu, kw = tmp_path / "gpu", {"exploratory": True, "loader": lambda *_: (tok, make), "device": "cpu"}
    with pytest.raises(RuntimeError, match="faltam"):
        run_analysis(paths, p, gpu)
    n = run_gpu(paths, p, gpu, **kw)
    assert not n["remaining"] and len(n["done"]) == 2 + 2 * 2 * 2
    assert not run_gpu(paths, p, gpu, worker="w1", **kw)["done"]                             # retomável
    rec = json.loads((gpu / "jobs" / "xlmr_base_poe_new_r1" / "job.json").read_text(encoding="utf-8"))
    assert set(rec["info"]["prior_fake"]) == {"s1", "s2", "s3"} and rec["n_test"] == 180     # nenhuma fonte nova no treino
    assert json.loads((gpu / "jobs" / "emb_xlmr_base" / "job.json").read_text(encoding="utf-8"))["n"] == 180
    _, ng = run_analysis(paths, p, gpu)
    assert set(ng["conclusion"]) == {"soma", "mitigacao", "depende"} and ng["checks"]["V3_embedding_max_abs_diff"] < 1e-4
    assert (pd.read_csv(tmp_path / "results" / "g" / "hypotheses.csv")["dp_semente"] > 0).all()
    shutil.copy(gpu / "jobs" / "xlmr_base_poe_new_r1" / "preds.parquet", gpu / "jobs" / "xlmr_base_poe_new_r2" / "preds.parquet")
    with pytest.raises(RuntimeError, match="corrompido"):
        run_analysis(paths, p, gpu)


def test_gate_and_limit(tmp_path):
    from provbias.a9.gpu import run_gpu

    paths, p, tok, make = _setup(tmp_path)
    (paths.root / "projeto").mkdir()
    f, p9 = paths.root / "projeto" / "preregistro_A9.yaml", a9_paths(paths)
    pr = {"status": "draft", "studies": ["a9-gpu", "a9-linear"]}
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    with pytest.raises(PreregistrationError, match="congele"):
        require_frozen_a9(paths, p, "a9-gpu")
    pr.update(status="frozen", corpus_sha256=sha256_file(p9.corpus), splits_sha256=sha256_file(p9.splits))
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_a9(paths, p, "a9-gpu") == "confirmatory" and len(artifacts(paths, p)) == 5
    with pytest.raises(PreregistrationError, match="Artefatos"):
        require_frozen_a9(paths, p, "a9-linear")
    with pytest.raises(PreregistrationError, match="não está"):
        require_frozen_a9(paths, p, "a9-analysis")
    kw = {"loader": lambda *_: (tok, make), "device": "cpu"}
    with pytest.raises(ValueError, match="limit"):
        run_gpu(paths, p, tmp_path / "o", limit=10, **kw)
    n = run_gpu(paths, p, tmp_path / "o", limit=12, exploratory=True, only=["xlmr_base_poe_new_r1"], **kw)
    rec = json.loads((tmp_path / "o" / "jobs" / n["done"][0] / "job.json").read_text(encoding="utf-8"))
    assert rec["n_train"] == 12 and rec["n_test"] == 12
