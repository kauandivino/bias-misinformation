"""Neutralização dos artefatos e placebos (adendo A10, §2).

Quatro artefatos, todos neutralizados por REMOÇÃO, com a mesma regra para qualquer item (a regra não vê fonte nem rótulo):

    comp  comprimento: só as W primeiras palavras
    meta  metatexto de checagem: veredito, nomes de checadores, moldura ("circula nas redes"), "(...)", "[...]", "?" final
    marc  marcas de plataforma e de veículo: URLs, emojis, @, "#", negrito do WhatsApp, "compartilhe", G1, "leia mais"...
    ent   nomes próprios e expressões de tempo

``meta``, ``marc`` e ``ent`` são máscaras de caracteres DISJUNTAS (prioridade nessa ordem) sobre o texto original; qualquer
combinação é a união das máscaras, e o corte por comprimento vem por último.

Placebos: a mesma quantidade de palavras removida sem mirar o artefato.
    p_<art>  apaga ao acaso, em cada item, tantas palavras quantas o artefato apagou, fora do artefato
    p_comp   corta cada fonte no mesmo total de palavras que ``comp``, mas mantém a ORDEM de tamanho (corte ∝ raiz do tamanho)
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from provbias.text.normalize import EMOJI_RE, URL_RE
from provbias.utils.seeds import derive_seed

DELETE = ("meta", "marc", "ent")
ARTIFACTS = ("comp", *DELETE)
ALL = "+".join(ARTIFACTS)

# Padrões aplicados ao texto em minúsculas e sem acentos, com o MESMO número de caracteres do original (``fold``).
META = [
    r"#\s?fake\b", r"\b(?:e|eh|sao) (?:falsos?|falsas?|fake|enganos[oa]s?|boatos?|mentira)(?: que)?\b", r"\bnao e verdade(?: que)?\b",
    r"\bverdadeiro ou falso\b", r"\bfato ou fake\b", r"\bfalso\s*[:!]", r"\bfake news\b", r"\bboatos?\b", r"\bdesmentid[oa]s?\b",
    r"\bdesment(?:e|em|iu|iram)\b", r"\bcheca(?:gem|gens|mos|d[oa]s?)\b", r"\bverificamos\b", r"\bfalsas? informac(?:ao|oes)\b",
    r"\binformac(?:ao|oes) falsas?\b", r"\bconteudos? (?:falsos?|enganosos?)\b", r"\bmontagem\b", r"\bsem evidencias?\b",
    r"\bconfirma-se\b", r"\bsera (?:verdade|mesmo)(?: que)?\b",
    r"\b(?:agencia )?lupa\b", r"\baos fatos\b", r"\bboatos\.org\b", r"\be-farsas\b", r"\bprojeto comprova\b", r"\bestadao verifica\b",
    r"\bafp checamos\b", r"\buol confere\b", r"\bpoligrafo\b", r"\bjornal observador\b",
    r"\bcircula(?:m|ndo)? (?:nas redes(?: sociais)?|n[oa] (?:facebook|instagram|twitter|tiktok|whatsapp|internet))\b",
    r"\bpublicac(?:ao|oes) (?:nas redes(?: sociais)?|que circulam?|virais|viral)\b", r"\bviraliz(?:ou|am|a|aram|ando)\b",
    r"\bpost(?:agem|agens|s)? (?:n[oa]|d[oa]) (?:facebook|instagram|twitter|tiktok|whatsapp)\b", r"\busuarios (?:compartilham|afirmam)\b",
    r"\bmensagem que circula\b", r"\bem video,",
    r"\(\s?(?:\.\.\.|…)\s?\)", r"\[(?!https?:|telefone\]|veja_)[^\]]{1,80}\]", r"\?\s*$",
]
MARC = [
    r"(?<!\w)@\w+", r"#(?=\w)", r"\*(?=[^*\n]{1,200}\*)|(?<=\S)\*",
    r"\bencaminhad[oa]s?\b", r"\bencaminhe(?:m)?\b", r"\bcompartilh(?:e|em|ar)\b", r"\brepass(?:e|em|ar|ando)\b", r"\bdivulguem?\b",
    r"\burgente\b", r"\bvejam?\b", r"\bassistam?\b", r"\bbo(?:m dia|a tarde|a noite)\b", r"\bgrupos? (?:de|do) (?:whatsapp|zap)\b",
    r"\bwhats ?app\b", r"\bzap\b",
    r"\bg1\b", r"\bfolha(?: de s(?:\.|ao) paulo)?\b", r"\b(?:o )?estadao\b", r"\bo estado de s(?:\.|ao) paulo\b", r"\buol\b", r"\bglobo\b",
    r"\bcorreio braziliense\b", r"\breuters\b", r"\bagencia (?:brasil|estado|senado|camara)\b", r"\br7\b", r"\bcnn\b", r"\bbbc\b", r"\bjovem pan\b",
    r"\bdiario do brasil\b", r"\bfolha do brasil\b", r"\bfoto ?: ?(?:reproducao|divulgacao)\b", r"\bleia (?:mais|tambem)\b", r"\bclique aqui\b",
    r"\bcom informacoes d[aeo]s?\b", r"\bfonte ?:", r"\[telefone\]",
]
MONTHS = "janeiro fevereiro marco abril maio junho julho agosto setembro outubro novembro dezembro".split()
TIME = [
    r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", r"\b(?:19|20)\d\d\b", rf"\b(?:\d{{1,2}}º? de )?(?:{'|'.join(MONTHS)})\b", r"\bdia \d{1,2}\b",
    r"\b(?:segunda|terca|quarta|quinta|sexta)-feira\b", r"\b\d{1,2}(?:h\d{0,2}|:\d{2})\b", r"\b(?:hoje|ontem|amanha|anteontem)\b",
]
_RX = {k: re.compile("|".join(f"(?:{p})" for p in v)) for k, v in {"meta": META, "marc": MARC, "time": TIME}.items()}
_WORD = re.compile(r"[^\W\d_]+")
_TOKEN = re.compile(r"\S+")
_VEC_TOKEN = re.compile(r"\w+")                    # palavras que o TF-IDF enxerga
_GLUE = "#*"                                       # apagados sem deixar espaço: "#brasil" -> "brasil"
_BREAK = set(".!?:;\"“”'‘’()[]-–—•*…|/")


def nfc(t: str | None) -> str:
    return unicodedata.normalize("NFC", t or "")


def fold(t: str) -> str:
    """Minúsculas, sem acentos e espaços simples, com exatamente um caractere por caractere de ``t``."""
    out = []
    for c in t:
        if c.isspace():
            out.append(" ")
            continue
        b = unicodedata.normalize("NFD", c)[0].lower() if ord(c) > 127 else c.lower()
        out.append(b if len(b) == 1 else c)
    return "".join(out)


# ------------------------------------------------------------------------------------ nomes próprios
def _words(t: str):
    """(palavra, início, fim, no meio da frase?)"""
    for m in _WORD.finditer(t):
        i = m.start() - 1
        newline = False
        while i >= 0 and t[i].isspace():
            newline |= t[i] == "\n"
            i -= 1
        yield m.group(), m.start(), m.end(), i >= 0 and not newline and t[i] not in _BREAK


def _shouting(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.5


def _cap(w: str) -> bool:
    return w[0].isupper() and len(w) > 1 and not (w.isupper() and len(w) > 5)


def gazetteer(texts: list[str], min_count: int = 5, share: float = 0.9) -> frozenset[str]:
    """Palavras quase sempre com inicial maiúscula no meio da frase. Aprendido no corpus, sem rótulo nem fonte."""
    cap, tot = Counter(), Counter()
    for t in texts:
        if _shouting(t):
            continue
        for w, _, _, mid in _words(t):
            if mid and len(w) > 2:
                f = fold(w)
                tot[f] += 1
                cap[f] += _cap(w)
    return frozenset(w for w, n in tot.items() if n >= min_count and cap[w] / n >= share)


# ------------------------------------------------------------------------------------ máscaras
def masks(t: str, gaz: frozenset[str]) -> dict[str, np.ndarray]:
    """Caracteres de cada artefato em ``t`` (já em NFC), sem sobreposição."""
    f, n = fold(t), len(t)
    m = {k: np.zeros(n, dtype=bool) for k in DELETE}
    for k in ("meta", "marc"):
        for x in _RX[k].finditer(f):
            m[k][x.start():x.end()] = True
    for rx in (URL_RE, EMOJI_RE):
        for x in rx.finditer(t):
            m["marc"][x.start():x.end()] = True
    ws = list(_words(t))
    mids = [_cap(w) for w, _, _, mid in ws if mid]
    by_case = bool(mids) and not _shouting(t) and np.mean(mids) < 0.5          # títulos Com Tudo Assim não contam
    for w, a, b, mid in ws:
        if (len(w) > 2 and fold(w) in gaz) or (by_case and mid and _cap(w)):
            m["ent"][a:b] = True
    for x in _RX["time"].finditer(f):
        m["ent"][x.start():x.end()] = True
    m["marc"] &= ~m["meta"]
    m["ent"] &= ~(m["meta"] | m["marc"])
    return m


def delete(t: str, mask: np.ndarray) -> str:
    """Apaga os caracteres marcados e recompõe os espaços. Um texto que ficaria vazio vira só ``.``."""
    if not mask.any():
        return squeeze(t)
    out = squeeze("".join(c if not x else ("" if c in _GLUE else " ") for c, x in zip(t, mask, strict=True)))
    return out or "."


def squeeze(t: str) -> str:
    return " ".join(t.split())


def cut(t: str, w: int) -> str:
    return " ".join(t.split()[:w])


def n_words(t: str) -> int:
    return len(t.split())


# ------------------------------------------------------------------------------------ placebos
def placebo_delete(t: str, mask: np.ndarray, rng: np.random.Generator) -> str:
    """Apaga, fora do artefato, tantas palavras quantas a neutralização apagou (no mínimo 1, se ela mudou o texto)."""
    if not mask.any():
        return squeeze(t)
    toks = [(m.start(), m.end()) for m in _TOKEN.finditer(t)]
    free = [i for i, (a, b) in enumerate(toks) if not mask[a:b].any()]
    d = min(max(1, len(toks) - n_words(delete(t, mask))), max(len(free) - 1, 0))
    drop = set(rng.choice(free, d, replace=False).tolist()) if d else set()
    return " ".join(t[a:b] for i, (a, b) in enumerate(toks) if i not in drop)


def ordered_cut(n: np.ndarray, w: int) -> np.ndarray:
    """Palavras a manter: o mesmo total de ``min(n, w)``, proporcional à raiz do tamanho (a ordem de tamanho fica)."""
    n = np.asarray(n, dtype=float)
    want, lo, hi = np.minimum(n, w).sum(), 0.0, float(n.max()) + 1.0

    def keep(c):
        return np.maximum(1, np.minimum(n, np.round(c * np.sqrt(n))))

    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if keep(mid).sum() < want else (lo, mid)
    return keep(hi).astype(int)


# ------------------------------------------------------------------------------------ todas as condições
def subsets() -> list[str]:
    """As 15 combinações não vazias dos 4 artefatos, na ordem de ``ARTIFACTS``."""
    return ["+".join(c) for r in range(1, 5) for c in combinations(ARTIFACTS, r)]


def _item(t: str, rid: str, gaz: frozenset[str], w: int, draws: int, master: int) -> dict[str, str]:
    """Condições que só dependem do próprio item (tudo, menos os cortes que precisam do total da fonte)."""
    m, out = masks(t, gaz), {}
    for s in subsets():
        ks = [k for k in s.split("+") if k != "comp"]
        x = delete(t, np.logical_or.reduce([m[k] for k in ks])) if ks else squeeze(t)
        out[s] = cut(x, w) if s.startswith("comp") else x
    for k in DELETE:
        for d in range(draws):
            out[f"p_{k}_{d}"] = placebo_delete(t, m[k], np.random.default_rng(derive_seed(master, "e3", "placebo", k, d, rid)))
    return out


def _chunk(raw, rids, *args) -> list[dict[str, str]]:
    return [_item(t, r, *args) for t, r in zip(raw, rids, strict=True)]


def build(corpus: pd.DataFrame, cfg: dict, master: int, gaz: frozenset[str] | None = None, n_jobs: int = 1
          ) -> tuple[pd.DataFrame, pd.DataFrame, frozenset[str]]:
    """``corpus``: rid, source, label, text. Devolve os textos por condição, a cobertura por item e o vocabulário de nomes.

    ``label`` só é usado no controle positivo (``plant``), que é um atalho artificial."""
    raw, rids, src = [nfc(t) for t in corpus["text"]], corpus["rid"].tolist(), corpus["source"].to_numpy()
    gaz = gazetteer(raw) if gaz is None else gaz
    W, step = int(cfg["window"]), 1000
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(raw[i:i + step], rids[i:i + step], gaz, W, int(cfg["placebo_draws"]), master)
                                    for i in range(0, len(raw), step))
    T = {"orig": corpus["text"].tolist(), **pd.DataFrame([r for p in parts for r in p]).to_dict("list")}
    n = np.array([n_words(t) for t in raw])
    for w in (W, *[int(x) for x in cfg["window_doses"]]):
        keep = np.zeros(n.size, dtype=int)
        for s in np.unique(src):
            keep[src == s] = ordered_cut(n[src == s], w)
        name = "comp" if w == W else f"comp{w}"
        T.setdefault(name, [cut(t, w) for t in raw])
        T[f"p_{name}_0"] = [cut(t, k) for t, k in zip(raw, keep, strict=True)]
    p, rng = cfg["plant"], np.random.default_rng(derive_seed(master, "e3", "plant"))
    rate = np.where(corpus["label"].to_numpy() == "fake", float(p["rate_fake"]), float(p["rate_true"]))
    T["plant"] = [f"{p['token']} {t}" if u < r else t for t, u, r in zip(T["orig"], rng.random(n.size), rate, strict=True)]
    base, cov = [squeeze(t) for t in raw], {"rid": rids, "n_words": n}
    vec = [vector_words(t) for t in raw]
    for c in [c for c in T if c != "orig"]:
        x = [squeeze(nfc(t)) for t in T[c]]
        cov[f"{c}|words"] = [n_words(t) for t in x]
        cov[f"{c}|touched"] = [a != b for a, b in zip(base, x, strict=True)]
        cov[f"{c}|touched_words"] = [a != b and v != vector_words(b) for a, b, v in zip(base, x, vec, strict=True)]
    return pd.DataFrame({"rid": rids, **T}), pd.DataFrame(cov), gaz


def vector_words(t: str) -> list[str]:
    """Sequência de palavras vista pelo TF-IDF (decide se um item foi tocado, para esse detector)."""
    return _VEC_TOKEN.findall(fold(nfc(t)))
