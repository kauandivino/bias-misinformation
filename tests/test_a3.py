"""Adendo A3 (ajuste fino): mecânica do treino com um BERT minúsculo aleatório em CPU (sem download)
e o fluxo completo GPU → importação → análises num projeto sintético (modo exploratório)."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from provbias.a3.finetune import build_detector, eval_batches, train_batches  # noqa: E402


def test_batches_cover_each_item_once():
    rng = np.random.default_rng(0)
    lengths = rng.integers(3, 200, 1000)
    b = train_batches(lengths, 16, 5, rng)
    flat = np.concatenate(b)
    assert sorted(flat.tolist()) == list(range(1000)) and max(len(x) for x in b) == 16
    e = eval_batches(lengths, 2000)
    assert sorted(np.concatenate(e).tolist()) == list(range(1000))
    assert all(len(x) == 1 or lengths[x].max() * len(x) <= 2000 for x in e)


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


def test_detector_pooling_is_padding_invariant():
    tok, make = _tiny(["a", "b", "c"])
    m = build_detector(make(), 0.0).eval()
    x = tok(["a b c", "a"], padding=True, return_tensors="pt")
    with torch.inference_mode():
        lb, pb, lay = m(x["input_ids"], x["attention_mask"], hidden=True)
        x1 = tok(["a"], return_tensors="pt")
        l1, p1, lay1 = m(x1["input_ids"], x1["attention_mask"], hidden=True)
    np.testing.assert_allclose(pb[1].numpy(), p1[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(lay[1].numpy(), lay1[0].numpy(), atol=1e-5)
    assert lay.shape[1] == 3  # embeddings + 2 camadas


def test_a3_end_to_end(tmp_path):
    from provbias.a3.analysis import run_analysis
    from provbias.a3.finetune import run_finetune
    from provbias.a3.integrate import run_integrate
    from provbias.e4.probes import run_probes
    from provbias.encoders.e2 import run_e2_family
    from provbias.experiments.e2_dependence import run_e2
    from test_encoders_a1 import _a1_params, _embeddings
    from test_experiments_smoke import _project

    paths, params = _project(tmp_path)
    _embeddings(paths, levels=("L0", "L4"))
    params = _a1_params(params)
    params["e2"]["c_grid"] = [0.25, 1.0]
    params["a2"] = {
        "representation": "toy", "n_boot": 20,
        "probe": {"levels": {"L0": ["src6", "prov5", "genre3", "pair", "control", "veracity", "b4r", "b2r"]},
                  "alpha_exponents": {"start": -3.0, "stop": 1.0, "step": 1.0},
                  "class_map": {"s2": "s23", "s3": "s23"}, "genre_groups": {"g1": ["s1"], "g2": ["s2", "s3"]},
                  "pair": ["s2", "s3"]},
        "erasure": {"level": "L0", "protocols": ["RG", "LODO"], "c_grid": [0.1, 1.0], "n_random": 2,
                    "residual_protocols": ["RG"], "mlp": {"hidden": 8, "max_iter": 30}, "mlp_variants": ["orig", "cond"],
                    "n_jobs": 1},
        "criteria": {"h5a_support": 0.3, "h5a_refute": 0.05, "control_max_macro_f1": 0.6, "h5b_delta": 0.02},
    }
    params["encoders"] = {"toy": {}}
    params["a3"] = {
        "base": "toy", "representation": "toy_ft", "n_boot": 20,
        "finetune": {"max_length": 32, "dropout": 0.1, "lr": 2e-3, "weight_decay": 0.01, "warmup_ratio": 0.1, "epochs": 4,
                     "batch_size": 16, "megabatch": 4, "max_grad_norm": 1.0, "fp16": True, "eval_token_budget": 512,
                     "max_restarts": 1},
        "matrix": {"jobs": [{"protocol": "RG", "model": "F1", "store": "layers"}, {"protocol": "RG", "model": "B4"},
                            {"protocol": "LODO", "model": "F1", "store": "last"}],
                   "seed_replicates": {"protocol": "RG", "fold": 0, "model": "F1", "n": 1}},
    }
    # referências: TF-IDF (E2), congelado (A1) e sondas congeladas (A2)
    run_e2(paths, params)
    run_e2_family(paths, params)
    run_probes(paths, params)

    words = sorted({w for t in pd.read_parquet(paths.corpus)["text"] for w in t.split()})
    tok, make = _tiny(words)
    out = tmp_path / "gpu"
    _, n = run_finetune(paths, params, out, exploratory=True, make_encoder=make, tokenizer=tok, device="cpu")
    assert not n["remaining"] and len(n["done"]) == 10
    rec = json.loads((out / "jobs" / "RG_0_F1_r0" / "job.json").read_text(encoding="utf-8"))
    assert rec["best_epoch"] in (1, 2, 3, 4) and rec["best_val_macro_f1"] > 0.5   # "mentira"/"fato" no texto
    assert np.load(out / "jobs" / "RG_0_F1_r0" / "layers.npy").shape[1:] == (3, 32)
    # retomável: nada a refazer
    _, n2 = run_finetune(paths, params, out, exploratory=True, make_encoder=make, tokenizer=tok, device="cpu")
    assert not n2["done"] and len(n2["skipped"]) == 10

    _, ni = run_integrate(paths, params, out, exploratory=True)
    assert set(ni["decisions"]) == {"H2", "H3A"} and ni["representation_checks_ok"]

    # adulteração de uma saída da GPU é detectada
    f = out / "jobs" / "LODO_s1_F1_r0" / "preds.parquet"
    good = f.read_bytes()
    p = pd.read_parquet(f)
    p.loc[0, "score"] = 0.123
    p.to_parquet(f, index=False)
    with pytest.raises(RuntimeError):
        run_integrate(paths, params, out, exploratory=True)
    f.write_bytes(good)
    run_integrate(paths, params, out)  # grava também o integrate_summary usado pela análise
    pred = pd.read_parquet(paths.processed / "encoders" / "toy_ft" / "predictions" / "e2.parquet")
    assert set(pred["protocol"]) == {"RG", "LODO"} and pred.loc[pred.protocol == "RG", "score_B4"].notna().all()
    a1 = pd.read_parquet(paths.processed / "encoders" / "toy" / "predictions" / "e2.parquet")
    m = pred.merge(a1, on=["protocol", "fold", "rid"], suffixes=("", "_a1"))
    assert len(m) == len(pred) and (m["score_B1"] == m["score_B1_a1"]).all()

    _, na = run_analysis(paths, params, out)
    assert {"H2·F", "H3A·F", "H5a·F", "H5b·F", "H5·F"} == set(na["decisions"])
    assert na["erasure_max_within_cov_after_cond"] < 1e-6
    cp = pd.read_csv(paths.results / "encoders" / "toy_ft" / "compare" / "compare_probes.csv")
    assert set(cp["layer"]) == {0, 1}   # camadas do A2 sintético (2 camadas na matriz congelada de teste)


def test_a3_gate_accepts_same_content_rewritten(tmp_path):
    import yaml

    from provbias.a3.common import CONTENT_KEYS, content_sha256, require_frozen_a3
    from provbias.experiments.gate import PreregistrationError
    from provbias.utils.hashing import sha256_file
    from test_experiments_smoke import _project

    paths, _ = _project(tmp_path)
    (paths.root / "projeto").mkdir()
    pr = {"status": "frozen", "studies": ["a3-finetune"], "corpus_sha256": sha256_file(paths.corpus),
          "splits_sha256": sha256_file(paths.splits),
          "content_sha256": {n: content_sha256(paths.processed / n, k) for n, k in CONTENT_KEYS.items()}}
    (paths.root / "projeto" / "preregistro_A3.yaml").write_text(yaml.safe_dump(pr), encoding="utf-8")
    assert require_frozen_a3(paths, "a3-finetune") == "confirmatory"
    # mesmo conteúdo gravado de outro jeito (outra compressão e ordem de linhas): bytes diferem, conteúdo não
    c = pd.read_parquet(paths.corpus)
    c.sample(frac=1, random_state=0).to_parquet(paths.corpus, index=False, compression="gzip")
    assert sha256_file(paths.corpus) != pr["corpus_sha256"]
    assert require_frozen_a3(paths, "a3-finetune") == "confirmatory"
    with pytest.raises(PreregistrationError):   # na CPU, só vale o hash do arquivo
        pr["studies"].append("a3-integrate")
        (paths.root / "projeto" / "preregistro_A3.yaml").write_text(yaml.safe_dump(pr), encoding="utf-8")
        require_frozen_a3(paths, "a3-integrate")
    c.loc[0, "label"] = "true" if c.loc[0, "label"] == "fake" else "fake"   # conteúdo alterado
    c.to_parquet(paths.corpus, index=False)
    with pytest.raises(PreregistrationError):
        require_frozen_a3(paths, "a3-finetune")
