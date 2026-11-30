"""Detecção de duplicatas exatas, por prefixo (truncamento) e quase-duplicatas.

Quase-duplicatas: shingles de n-gramas de caracteres sobre ``dedup_normalize(text)``, MinHash com
família universal de hashes + LSH por bandas para GERAR candidatos, e Jaccard EXATO para
VERIFICAR cada par. Assim a aproximação do MinHash afeta apenas o recall (testado), nunca a
precisão dos pares reportados. Implementação própria, determinística e sem dependências.
"""

from __future__ import annotations

import zlib
from collections import defaultdict

import numpy as np
import pandas as pd

from provbias.utils.logging import get_logger

log = get_logger(__name__)

_PRIME = np.uint64(4294967291)  # maior primo < 2**32
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy>=2 / numpy<2


# --------------------------------------------------------------------------------- exatas
def exact_groups(norm_texts: pd.Series) -> pd.Series:
    """Id do grupo de igualdade exata (sobre o texto normalizado) = posição da 1ª ocorrência."""
    first = {}
    out = np.empty(len(norm_texts), dtype=np.int64)
    for pos, t in enumerate(norm_texts.tolist()):
        out[pos] = first.setdefault(t, pos)
    return pd.Series(out, index=norm_texts.index)


# ----------------------------------------------------------------------- prefixo/truncamento
def prefix_pairs(token_lists: list[list[str]], k: int) -> list[tuple[int, int]]:
    """Pares (curto, longo) em que o texto curto (>= k tokens) é prefixo exato em tokens do longo."""
    buckets: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, toks in enumerate(token_lists):
        if len(toks) >= k:
            buckets[tuple(toks[:k])].append(i)
    pairs = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda i: (len(token_lists[i]), i))
        for a_pos, a in enumerate(members):
            ta = token_lists[a]
            for b in members[a_pos + 1:]:
                tb = token_lists[b]
                if len(tb) > len(ta) and tb[: len(ta)] == ta:
                    pairs.append((a, b))
    return pairs


# ------------------------------------------------------------------------- quase-duplicatas
def shingle_hashes(text: str, n: int) -> np.ndarray:
    """Conjunto (ordenado, único) de hashes CRC32 dos n-gramas de caracteres."""
    if len(text) < n:
        return np.array([zlib.crc32(text.encode("utf-8"))], dtype=np.uint32) if text else np.empty(0, np.uint32)
    hs = {zlib.crc32(text[i:i + n].encode("utf-8")) for i in range(len(text) - n + 1)}
    return np.fromiter(hs, dtype=np.uint32, count=len(hs))  # ordem irrelevante p/ MinHash


def minhash_signatures(sets: list[np.ndarray], num_perm: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_PRIME), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(_PRIME), size=num_perm, dtype=np.uint64)
    sig = np.full((len(sets), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, s in enumerate(sets):
        if s.size == 0:
            continue
        x = s.astype(np.uint64)[None, :]          # (1, m) ; a*x + b < 2**64 pois a,b,x < 2**32
        hv = (a[:, None] * x + b[:, None]) % _PRIME  # (num_perm, m)
        sig[i] = hv.min(axis=1)
    return sig


def _bands_for(num_perm: int, threshold: float) -> tuple[int, int]:
    """Escolhe (b, r), b*r <= num_perm, minimizando o erro em torno do limiar (como no datasketch)."""
    best, best_err = (num_perm, 1), float("inf")
    xs = np.linspace(0, 1, 201)
    for b in range(1, num_perm + 1):
        r = num_perm // b
        if r == 0:
            continue
        p = 1 - (1 - xs ** r) ** b
        fp = _trapezoid(p[xs < threshold], xs[xs < threshold]) if (xs < threshold).any() else 0.0
        fn = _trapezoid(1 - p[xs >= threshold], xs[xs >= threshold])
        err = 0.5 * fp + 0.5 * fn
        if err < best_err:
            best, best_err = (b, r), err
    return best


def lsh_candidates(sig: np.ndarray, threshold: float, max_bucket: int = 5000) -> set[tuple[int, int]]:
    n, num_perm = sig.shape
    b, r = _bands_for(num_perm, threshold)
    cands: set[tuple[int, int]] = set()
    skipped = 0
    valid = sig[:, 0] != np.iinfo(np.uint64).max
    for band in range(b):
        block = np.ascontiguousarray(sig[:, band * r:(band + 1) * r])
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i in np.flatnonzero(valid):
            buckets[block[i].tobytes()].append(int(i))
        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > max_bucket:
                skipped += 1
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    cands.add((members[x], members[y]))
    if skipped:
        log.warning("LSH: %d baldes com mais de %d itens ignorados (registrar no relatório)", skipped, max_bucket)
    log.info("LSH (b=%d, r=%d, limiar≈%.2f): %d pares candidatos", b, r, threshold, len(cands))
    return cands


def verify_pairs(sets: list[np.ndarray], cands: set[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    for i, j in sorted(cands):
        si, sj = sets[i], sets[j]
        inter = np.intersect1d(si, sj, assume_unique=True).size
        union = si.size + sj.size - inter
        rows.append((i, j, inter / union if union else 0.0, inter / max(1, min(si.size, sj.size))))
    return pd.DataFrame(rows, columns=["i", "j", "jaccard", "containment"])


def near_duplicate_pairs(norm_texts: list[str], char_ngram: int, num_perm: int, seed: int,
                         lsh_threshold: float) -> pd.DataFrame:
    """Pares verificados (posições em ``norm_texts``) com Jaccard exato >= ``lsh_threshold``.

    Recebe textos já deduplicados exatamente (um representante por grupo) para evitar baldes
    gigantes de cópias idênticas.
    """
    sets = [np.unique(shingle_hashes(t, char_ngram)) for t in norm_texts]
    sig = minhash_signatures(sets, num_perm, seed)
    cands = lsh_candidates(sig, lsh_threshold)
    pairs = verify_pairs(sets, cands)
    return pairs[pairs["jaccard"] >= lsh_threshold].reset_index(drop=True)


# ------------------------------------------------------------------------------- clusters
class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:  # compressão de caminho
            p[x], x = root, p[x]
        return int(root)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # raiz = menor índice -> id de cluster determinístico
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self.parent[hi] = lo

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.parent))])
