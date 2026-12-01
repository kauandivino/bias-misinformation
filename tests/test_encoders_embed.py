"""Mecânica da extração de embeddings (adendo A1) com um BERT minúsculo aleatório — sem download.

Verifica: (i) o plano de lotes cobre cada item uma vez e respeita o orçamento de tokens; (ii) a média
mascarada é invariante ao padding (o embedding de um texto não depende de com quem ele divide o
lote); (iii) a retomada a partir de blocos gravados produz exatamente os mesmos bytes; (iv) as linhas
saem na ordem do corpus.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from provbias.encoders.embed import embed_level, encode_batch, plan_batches, plan_chunks  # noqa: E402

WORDS = ["a", "casa", "governo", "vacina", "notícia", "falsa", "verdade", "whatsapp", "presidente",
         "brasil", "saúde", "urgente", "compartilhe", "segundo", "fonte", "oficial"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, *[f"##{c}" for c in "abcdefghij"]]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = transformers.BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=False)
    torch.manual_seed(0)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64, max_position_embeddings=64)
    model = transformers.BertModel(cfg).eval()
    return tok, model


def _texts(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series([" ".join(rng.choice(WORDS, size=int(rng.integers(3, 40)))) for _ in range(n)],
                     index=[f"r{i}" for i in range(n)])


def test_plan_batches_cover_once_and_respect_budget():
    lengths = np.array([5, 50, 7, 30, 64, 64, 2, 12, 40, 9])
    batches = plan_batches(lengths, max_length=48, batch_tokens=100)
    flat = np.concatenate(batches)
    assert sorted(flat.tolist()) == list(range(len(lengths)))
    eff = np.minimum(lengths, 48)
    for b in batches:
        assert len(b) == 1 or eff[b].max() * len(b) <= 100
    assert all(np.diff(eff[flat]) <= 0)  # comprimento decrescente
    chunks = plan_chunks(batches, lengths, 48, chunk_tokens=120)
    assert sum(len(c) for c in chunks) == len(batches)


def test_masked_mean_is_padding_invariant(tiny):
    tok, model = tiny
    texts = _texts(6).tolist()
    batch_last, batch_layers = encode_batch(tok, model, texts, 64, store_layers=True)
    for i, t in enumerate(texts):
        alone, alone_layers = encode_batch(tok, model, [t], 64, store_layers=True)
        np.testing.assert_allclose(batch_last[i], alone[0], atol=1e-5)
        np.testing.assert_allclose(batch_layers[i], alone_layers[0], atol=1e-5)
    np.testing.assert_allclose(batch_layers[:, -1], batch_last, atol=1e-6)  # última camada = "last"


def test_embed_level_resume_and_order(tiny, tmp_path):
    tok, model = tiny
    texts = _texts(40)
    cfg = {"max_length": 64, "batch_tokens": 120, "chunk_tokens": 150, "store_layers": True}
    embed_level(tok, model, texts, tmp_path, "L0", cfg, cleanup=False)
    a = np.load(tmp_path / "L0.npy")
    a_layers = np.load(tmp_path / "L0_layers.npy")
    parts = sorted((tmp_path / "_parts" / "L0").glob("*.npz"))
    assert len(parts) > 2
    parts[1].unlink()  # simula interrupção: um bloco perdido
    embed_level(tok, model, texts, tmp_path, "L0", cfg)  # retoma e, ao fim, apaga os blocos
    assert not (tmp_path / "_parts" / "L0").exists()
    assert np.load(tmp_path / "L0.npy").tobytes() == a.tobytes()
    assert np.load(tmp_path / "L0_layers.npy").tobytes() == a_layers.tobytes()
    idx = pd.read_parquet(tmp_path / "L0_index.parquet")
    assert idx["rid"].tolist() == texts.index.tolist()
    for i in (0, 17, 39):
        alone, _ = encode_batch(tok, model, [texts.iloc[i]], 64, store_layers=False)
        np.testing.assert_allclose(a[i], alone[0], atol=1e-5)


def test_verify_detects_misaligned_rows(tiny, tmp_path):
    from provbias.encoders.verify import verify_level

    tok, model = tiny
    texts = _texts(30)
    cfg = {"max_length": 64, "batch_tokens": 200, "chunk_tokens": 400, "store_layers": True}
    embed_level(tok, model, texts, tmp_path, "L0", cfg)
    r = verify_level(tok, model, texts, tmp_path, "L0", 64, np.random.default_rng(0), n_sample=30, n_longest=0)
    assert r["ok"] and r["max_rel_diff_last"] < 1e-5 and r["rids_match_level_texts"]
    x = np.load(tmp_path / "L0.npy")
    x[[3, 4]] = x[[4, 3]]  # duas linhas trocadas (rid → linha errado)
    np.save(tmp_path / "L0.npy", x)
    r = verify_level(tok, model, texts, tmp_path, "L0", 64, np.random.default_rng(0), n_sample=30, n_longest=0)
    assert not r["ok"] and r["max_rel_diff_last"] > 1e-2
