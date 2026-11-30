import numpy as np
import pandas as pd

from provbias.audit import duplicates as D


def test_exact_groups_point_to_first_occurrence():
    s = pd.Series(["a b", "c", "a b", "c", "d"])
    assert D.exact_groups(s).tolist() == [0, 1, 0, 1, 4]


def test_prefix_pairs_detect_truncation_only():
    full = "um dois tres quatro cinco seis sete oito".split()
    trunc = full[:5]
    other = "um dois tres quatro cinco nove dez".split()
    pairs = D.prefix_pairs([full, trunc, other], k=5)
    assert (1, 0) in pairs          # truncado é prefixo do completo
    assert (1, 2) in pairs          # e também prefixo de "other" (mesmos 5 primeiros tokens)
    assert (0, 2) not in pairs and (2, 0) not in pairs


def test_shingles_and_exact_jaccard():
    a = np.unique(D.shingle_hashes("abcdefgh", 5))
    b = np.unique(D.shingle_hashes("abcdefgh", 5))
    assert a.size == 4  # abcde bcdef cdefg defgh
    pairs = D.verify_pairs([a, b], {(0, 1)})
    assert pairs.loc[0, "jaccard"] == 1.0


def _mutate(text: str, k: int, rng: np.random.Generator) -> str:
    chars = list(text)
    for pos in rng.choice(len(chars), size=k, replace=False):
        chars[pos] = "x"
    return "".join(chars)


def test_near_duplicate_recall_and_precision_on_synthetic_corpus():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(5000)]
    base = [" ".join(rng.choice(vocab, size=60)) for _ in range(200)]
    near = [_mutate(t, 6, rng) for t in base[:100]]  # ~6 caracteres trocados -> Jaccard alto
    texts = base + near
    pairs = D.near_duplicate_pairs(texts, char_ngram=5, num_perm=128, seed=3, lsh_threshold=0.5)
    found = {(int(i), int(j)) for i, j in zip(pairs["i"], pairs["j"], strict=True)}
    expected = {(k, 200 + k) for k in range(100)}
    recall = len(found & expected) / len(expected)
    assert recall >= 0.99
    # nenhum par entre textos-base independentes (precisão garantida pela verificação exata)
    assert all(j >= 200 for _, j in found)
    assert (pairs["jaccard"] >= 0.5).all()


def test_union_find_deterministic_roots():
    uf = D.UnionFind(5)
    uf.union(3, 1)
    uf.union(4, 3)
    assert uf.labels().tolist() == [0, 1, 2, 1, 1]
