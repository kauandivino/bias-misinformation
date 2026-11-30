"""Escada de normalização do Estudo E1 (pré-projeto §9.4).

Cada nível remove uma camada de sinal superficial; se a fonte continua identificável nos níveis
altos, a proveniência está no estilo/conteúdo, não em tokens isoláveis.

  L0  texto bruto
  L1  sem URLs
  L2  L1 + minúsculas, sem acentos, espaços colapsados
  L3  L2 + sem emojis, #, @menções, marcas de edição de citação "(...)"/colchetes, negrito do WhatsApp
  L4  forma de deduplicação: só palavras (sem pontuação)
  L5  L4 + janela contígua de W tokens em posição aleatória (só itens com >= W tokens): remove
      comprimento e posição (título/boilerplate)
  L6  como L5, mas com entidades (palavras capitalizadas fora do início de frase) e números
      mascarados ANTES da normalização
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from provbias.text.normalize import EMOJI_RE, URL_RE, dedup_normalize, light_normalize

LEVELS = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")

_MENTION = re.compile(r"(?<!\w)@\w+")
_HASH = re.compile(r"#(?=\w)")
_ELLIPSIS = re.compile(r"\(\s?\.\.\.\s?\)|\[\s?\.\.\.\s?\]")
_BRACKETS = re.compile(r"[\[\]]")
_WA_BOLD = re.compile(r"\*([^*\n]{1,200})\*")
_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-ZÀ-Ý][\wÀ-ÿ]+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _l1(t: str) -> str:
    return URL_RE.sub(" ", t)


def _l3(t: str) -> str:
    t = EMOJI_RE.sub(" ", _l1(t))
    t = _MENTION.sub(" ", t)
    t = _HASH.sub("", t)
    t = _ELLIPSIS.sub(" ", t)
    t = _BRACKETS.sub("", t)
    t = _WA_BOLD.sub(r"\1", t)
    return light_normalize(t)


def mask_entities(t: str) -> str:
    t = _NUM.sub(" NUM ", t)
    return _CAP.sub(" ENT ", t)


def window(text_norm: str, w: int, rng: np.random.Generator) -> str | None:
    toks = text_norm.split()
    if len(toks) < w:
        return None
    start = int(rng.integers(0, len(toks) - w + 1))
    return " ".join(toks[start:start + w])


def apply_level(texts: pd.Series, level: str, w: int = 12, seed: int = 0) -> pd.Series:
    """Aplica o nível; nos níveis L5/L6 itens curtos viram NaN (devem ser excluídos e contados)."""
    if level not in LEVELS:
        raise ValueError(level)
    t = texts.fillna("")
    if level == "L0":
        return t
    if level == "L1":
        return t.map(_l1)
    if level == "L2":
        return t.map(lambda s: light_normalize(_l1(s)))
    if level == "L3":
        return t.map(_l3)
    if level == "L4":
        return t.map(dedup_normalize)
    rng = np.random.default_rng(seed)
    base = t.map(dedup_normalize) if level == "L5" else t.map(lambda s: dedup_normalize(mask_entities(s)))
    return base.map(lambda s: window(s, w, rng))
