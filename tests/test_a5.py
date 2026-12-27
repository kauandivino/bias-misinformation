"""Adendo A5 (mitigação durante o treino): objetivos de treino (unidade), reservas entre GPUs, portão e o
fluxo completo A3 (ERM) → A5 (métodos) → análise num projeto sintético com um BERT minúsculo em CPU."""

import json

import numpy as np
import pandas as pd
import pytest

from provbias.a5 import losses as L


def test_source_label_weights_balance_each_source():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 500)
    y = (rng.uniform(size=500) < np.array([0.9, 0.5, 0.2, 0.7])[s]).astype(int)
    s[:10], y[:10] = 4, 1                           # fonte com uma só classe
    w = L.source_label_weights(s, y)
    for k in range(4):
        m = s == k
        assert np.isclose(w[m & (y == 1)].sum(), w[m & (y == 0)].sum())
        assert np.isclose(w[m].sum(), m.sum())      # massa da fonte preservada
    assert np.all(w[s == 4] == 1.0)
    # no conjunto ponderado, P(y=1 | s) = 1/2 em toda fonte com as duas classes
    for k in range(4):
        m = s == k
        assert np.isclose(np.sum(w[m] * y[m]) / w[m].sum(), 0.5)


def test_source_prior_laplace():
    s = np.array([0, 0, 0, 1])
    y = np.array([1, 1, 0, 0])
    lp = L.source_prior_logp(s, y, 3, smoothing=1.0)
    np.testing.assert_allclose(np.exp(lp), [[2 / 5, 3 / 5], [2 / 3, 1 / 3], [1 / 2, 1 / 2]])


def test_ganin_schedule_and_balanced_weights():
    assert L.ganin_lambda(0.0) == 0.0
    assert 0.999 < L.ganin_lambda(1.0) < 1.0
    assert L.ganin_lambda(0.5, 2.0) == pytest.approx(2.0 * (2 / (1 + np.exp(-5)) - 1))
    w = L.balanced_class_weights(np.array([0, 0, 0, 1, 2, 2]), 4)
    np.testing.assert_allclose(w, [6 / 9, 6 / 3, 6 / 6, 0.0])


def test_worst_group_and_eta2():
    from provbias.a5.analysis import eta2_source_given_label
    from provbias.a5.train import worst_group_accuracy

    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.3])
    assert worst_group_accuracy(y, p, s, 1) == 0.0          # grupo (1, 1): 0,3 < 0,5
    assert worst_group_accuracy(y, p, s, 2) == 0.5          # só grupos com >= 2 itens
    z_lab = np.array([-1.5, -0.5, 0.5, 1.5, -1.0, 1.0])     # médias por (fonte, rótulo) iguais às do rótulo
    assert eta2_source_given_label(z_lab, s, y) == pytest.approx(0.0)   # a fonte nada explica
    z_src = np.where(s == 1, 3.0, -3.0) + np.where(y == 1, 1.0, -1.0)  # dentro do rótulo, só a fonte varia
    assert eta2_source_given_label(z_src, s, y) == pytest.approx(1.0)


def test_boot_counts_matches_stratified_weights():
    from provbias.a5.analysis import boot_counts
    from provbias.eval.fast_bootstrap import stratified_weights

    strata = np.array(list("aabbbcccc"))
    W = stratified_weights(strata, 7, 123)
    np.testing.assert_array_equal(np.array(list(boot_counts(strata, 7, 123))), W)


def test_claim_is_exclusive(tmp_path):
    from provbias.a5.common import claim

    assert claim(tmp_path, "rw_RG_0_r0", "w0")
    assert not claim(tmp_path, "rw_RG_0_r0", "w1")
    assert json.loads((tmp_path / "claims" / "rw_RG_0_r0" / "worker.json").read_text())["worker"] == "w0"


def test_matrix_of_the_real_params():
    import yaml

    from provbias.a5.common import a3_reference_ids, jobs

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    folds = {"RG": [str(i) for i in range(5)], "LODO": params["a5"]["matrix"]["protocols"]["LODO"]["folds"]}
    js = jobs(params, folds)
    assert len(js) == 2 + 4 * (5 + 5) + 2 * 5
    assert [j.id for j in js[:2]] == ["erm_RG_0_r0", "erm_LODO_covid19br_r0"]
    assert sum(j.store == "last" for j in js) == 4 * 5
    assert "mumin_pt" not in {j.fold for j in js}
    ref = a3_reference_ids(params, folds)
    assert len(ref) == 5 + 5 + 2 and "RG_0_F1_r2" in ref


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_poe_uniform_prior_is_plain_cross_entropy_and_grl_flips_gradient():
    import torch.nn.functional as F

    torch.manual_seed(0)
    logits = torch.randn(8, 2)
    y = torch.randint(0, 2, (8,))
    lp = torch.log(torch.full((8, 2), 0.5))
    assert torch.allclose(L.poe_loss(logits, lp, y), F.cross_entropy(logits, y), atol=1e-6)
    # prior informativo: o principal paga menos pelo que o prior já explica
    lp2 = torch.log(torch.tensor([[0.1, 0.9]]).repeat(8, 1))
    assert L.poe_loss(logits, lp2, torch.ones(8, dtype=torch.long)) < F.cross_entropy(logits, torch.ones(8, dtype=torch.long))
    x = torch.randn(4, 3, requires_grad=True)
    out = L.grad_reverse(x, 0.7)
    assert torch.equal(out, x)
    out.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.7))


def test_group_dro_matches_reference_update():
    q0 = np.full(4, 0.25)
    li = torch.tensor([1.0, 3.0, 2.0, 0.5])
    g = torch.tensor([0, 0, 2, 2])                   # grupos 1 e 3 ausentes
    st = L.GroupDRO(4, 0.1, "cpu")
    loss = st.loss(li, g)
    gl = np.array([2.0, 0.0, 1.25, 0.0])
    q1 = L.dro_update(q0, gl, 0.1)
    np.testing.assert_allclose(st.q.numpy(), q1, rtol=1e-6)
    assert float(loss) == pytest.approx(float(np.dot(q1, gl)), rel=1e-6)


def _tiny(words):
    import tempfile
    from pathlib import Path

    d = Path(tempfile.mkdtemp())
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = transformers.BertTokenizerFast(vocab=str(d / "vocab.txt"), do_lower_case=False)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                  intermediate_size=64, max_position_embeddings=64)

    def make():
        torch.manual_seed(0)
        return transformers.BertModel(cfg)

    return tok, make


def _params(params):
    params["encoders"] = {"toy": {}}
    params["a2"] = {"representation": "toy",
                    "probe": {"levels": {"L0": ["src6", "control"]}, "alpha_exponents": {"start": -3.0, "stop": 1.0, "step": 1.0},
                              "class_map": {"s2": "s23", "s3": "s23"}, "genre_groups": {"g1": ["s1"], "g2": ["s2", "s3"]},
                              "pair": ["s2", "s3"]}}
    params["a3"] = {
        "base": "toy", "representation": "toy_ft", "n_boot": 20,
        "finetune": {"max_length": 32, "dropout": 0.1, "lr": 2e-3, "weight_decay": 0.01, "warmup_ratio": 0.1, "epochs": 3,
                     "batch_size": 16, "megabatch": 4, "max_grad_norm": 1.0, "fp16": True, "eval_token_budget": 512,
                     "max_restarts": 1},
        "matrix": {"jobs": [{"protocol": "RG", "model": "F1", "store": "layers"},
                            {"protocol": "LODO", "model": "F1", "store": "last"}],
                   "seed_replicates": {"protocol": "RG", "fold": 0, "model": "F1", "n": 1}},
    }
    params["a4"] = {"k_grid": [10], "k_main": 10, "pi_train": 0.5, "em": {"tol": 1e-10, "clip": 1e-12},
                    "platt": {"lambda": 1.0}, "ece_bins": 10, "n_point_draws": 4, "n_point_splits": 4, "n_boot": 6}
    params["a5"] = {
        "base": "toy",
        "methods": {"rw": {}, "poe": {"smoothing": 1.0},
                    "adv": {"lambda_max": 1.0, "gamma": 10.0, "hidden": 16, "dropout": 0.1, "lr_mult": 10.0},
                    "dro": {"eta": 0.01}},
        "matrix": {"erm_sanity": [{"protocol": "RG", "fold": "0"}, {"protocol": "LODO", "fold": "s1"}],
                   "methods": ["rw", "poe", "adv", "dro"],
                   "protocols": {"RG": {"folds": "all", "store": "last"},
                                 "LODO": {"folds": ["s1", "s2", "s3"], "store": "none"}},
                   "erm_replicates": {"protocol": "LODO", "n": 2}},
        "val_min_group": 3, "a3_src": "a3gpu",
        "analysis": {"min_per_class": 10, "min_group_test": 10, "n_boot": 40, "n_boot_probe": 20, "alpha": 0.05,
                     "probe_tasks": ["src6", "control"], "n_jobs": 1},
        "sanity": {"max_abs_auroc": 0.01, "max_abs_macro_f1": 0.02},
        "hypotheses": {"h7a": {"sesoi": 0.02}, "h7b": {"margin": 0.02}, "h7c": {"sesoi": 0.03}},
    }
    return params


def test_a5_end_to_end(tmp_path):
    from provbias.a3.finetune import run_finetune as run_a3
    from provbias.a5.analysis import run_analysis
    from provbias.a5.train import run_finetune
    from test_experiments_smoke import _project

    paths, params = _project(tmp_path)
    params = _params(params)
    words = sorted({w for t in pd.read_parquet(paths.corpus)["text"] for w in t.split()})
    tok, make = _tiny(words)
    a3 = tmp_path / "a3gpu"
    _, n3 = run_a3(paths, params, a3, exploratory=True, make_encoder=make, tokenizer=tok, device="cpu")
    assert not n3["remaining"] and len(n3["done"]) == 7

    out = tmp_path / "a5gpu"
    _, n = run_finetune(paths, params, out, exploratory=True, make_encoder=make, tokenizer=tok, device="cpu")
    assert not n["remaining"] and len(n["done"]) == 2 + 4 * 6 + 2 * 3
    rec = json.loads((out / "jobs" / "adv_RG_0_r0" / "job.json").read_text(encoding="utf-8"))
    assert "adv_val_balanced_acc" in rec["attempts"][-1]["curve"][0]
    assert set(json.loads((out / "jobs" / "poe_LODO_s1_r0" / "job.json").read_text(encoding="utf-8"))["info"]["prior_fake"]) == {"s2", "s3"}
    pe = pd.read_parquet(out / "jobs" / "dro_LODO_s2_r0" / "preds_epochs.parquet")
    assert sorted(pe["epoch"].unique()) == [1, 2, 3]
    assert np.load(out / "jobs" / "rw_RG_1_r0" / "last.npy").shape[1] == 32
    # números aleatórios comuns: o ERM do A5 reproduz o A3 bit a bit em CPU
    p3 = pd.read_parquet(a3 / "jobs" / "RG_0_F1_r0" / "preds.parquet")
    p5 = pd.read_parquet(out / "jobs" / "erm_RG_0_r0" / "preds.parquet")
    np.testing.assert_array_equal(p3["score"].to_numpy(), p5["score"].to_numpy())
    # retomável e com reservas: nada a refazer; outro processo não pega tarefa reservada
    _, n2 = run_finetune(paths, params, out, exploratory=True, make_encoder=make, tokenizer=tok, device="cpu", worker="w1")
    assert not n2["done"] and len(n2["skipped"]) == 32

    params["_a5_out"] = str(paths.root / "results" / "a5" / "exploratory")
    _, na = run_analysis(paths, params, out, a3)
    assert len(na["decisions"]) == 12 and set(na["effective"]) == {"rw", "poe", "adv", "dro"}
    assert na["checks"]["V2_representations_ok"] and na["checks"]["V4_sanity_ok"]
    res = paths.root / "results" / "a5" / "exploratory"
    h = pd.read_csv(res / "hypotheses_a5.csv")
    assert list(h["hipotese"].str.slice(0, 3).unique()) == ["H7a", "H7b", "H7c"]
    assert (h["ic_low"] <= h["estimativa"] + 1e-12).all() and (h["dp_semente"] >= 0).all()
    assert h.loc[h["hipotese"] == "H7b·rw", "estatistica"].str.contains("3 folds").all()
    assert len(pd.read_csv(res / "sensitivity_reference_a5env.csv")) == 8
    san = pd.read_csv(res / "check_v4_sanity.csv")
    assert (san["max_abs_delta_score"] == 0).all()
    pr = pd.read_csv(res / "probe_source.csv")
    assert set(pr["metodo"]) == {"erm", "rw", "poe", "adv", "dro"}
    assert (res / "fig_a5_decisions.png").exists() and (res / "report_a5.md").exists()

    # adulteração de uma saída da GPU é detectada
    f = out / "jobs" / "rw_LODO_s1_r0" / "preds.parquet"
    p = pd.read_parquet(f)
    p.loc[0, "score"] = 0.123
    p.to_parquet(f, index=False)
    with pytest.raises(RuntimeError):
        run_analysis(paths, params, out, a3)


def test_a5_gate(tmp_path):
    import yaml

    from provbias.a5.common import require_frozen_a5
    from provbias.experiments.gate import PreregistrationError
    from provbias.utils.hashing import sha256_file
    from test_experiments_smoke import _project

    paths, params = _project(tmp_path)
    params = _params(params)
    (paths.root / "projeto").mkdir()
    pr = {"status": "draft", "studies": ["a5-finetune", "a5-analysis"]}
    f = paths.root / "projeto" / "preregistro_A5.yaml"
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_a5(paths, params, "a5-finetune", allow_exploratory=True) == "exploratory"
    with pytest.raises(PreregistrationError):
        require_frozen_a5(paths, params, "a5-finetune")
    pr.update({"status": "frozen", "corpus_sha256": sha256_file(paths.corpus), "splits_sha256": sha256_file(paths.splits)})
    f.write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_a5(paths, params, "a5-finetune") == "confirmatory"
    with pytest.raises(PreregistrationError):      # na CPU, faltam os job.json do A3 congelados
        require_frozen_a5(paths, params, "a5-analysis")
