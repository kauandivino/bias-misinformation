"""Atributos superficiais (não semânticos) de texto.

Usados (i) no inventário de artefatos do Estudo 0 e (ii) como entrada do baseline B3
("só superficial") do Estudo 2. Nenhum depende de vocabulário de conteúdo.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from provbias.text.lexicons import lexicon_flags
from provbias.text.normalize import EMOJI_RE, URL_RE, dedup_normalize

_HASHTAG = re.compile(r"(?<!\w)#\w+")
_MENTION = re.compile(r"(?<!\w)@\w+")
_WA_BOLD = re.compile(r"\*[^*\n]{1,200}\*")
_LETTER = re.compile(r"[^\W\d_]", flags=re.UNICODE)
_UPPER = re.compile(r"[A-ZÀ-ÖØ-Þ]")
_DIGIT = re.compile(r"\d")

SURFACE_COLUMNS = [
    "n_chars", "n_tokens", "n_tokens_norm", "n_urls", "n_emojis", "n_hashtags", "n_mentions",
    "n_exclam", "n_question", "n_newlines", "n_wa_bold", "upper_ratio", "digit_ratio",
]


def surface_features(text: str | None) -> dict[str, float]:
    t = text or ""
    letters = len(_LETTER.findall(t))
    return {
        "n_chars": len(t),
        "n_tokens": len(t.split()),
        "n_tokens_norm": len(dedup_normalize(t).split()),
        "n_urls": len(URL_RE.findall(t)),
        "n_emojis": len(EMOJI_RE.findall(t)),
        "n_hashtags": len(_HASHTAG.findall(t)),
        "n_mentions": len(_MENTION.findall(t)),
        "n_exclam": t.count("!"),
        "n_question": t.count("?"),
        "n_newlines": t.count("\n"),
        "n_wa_bold": len(_WA_BOLD.findall(t)),
        "upper_ratio": (len(_UPPER.findall(t)) / letters) if letters else 0.0,
        "digit_ratio": (len(_DIGIT.findall(t)) / len(t)) if t else 0.0,
    }


def surface_frame(texts: pd.Series, with_lexicons: bool = True) -> pd.DataFrame:
    rows = []
    for t in texts.tolist():
        feats = surface_features(t)
        if with_lexicons:
            feats.update(lexicon_flags(t))
        rows.append(feats)
    out = pd.DataFrame(rows, index=texts.index)
    return out.astype({c: np.float64 for c in ("upper_ratio", "digit_ratio")})
