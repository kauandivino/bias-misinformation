"""Normalizações de texto.

- ``light_normalize``: NFKC, minúsculas, sem acentos, espaços colapsados. Mantém pontuação,
  ``#`` e ``@`` (usada pelos léxicos de metatexto e marcadores).
- ``dedup_normalize``: além da anterior, remove URLs, emojis e toda pontuação. Define a
  igualdade "exata" de textos para deduplicação e a contagem de tokens.
"""

from __future__ import annotations

import re
import unicodedata

# URLs explícitas (esquema ou www.) e domínios "nus" com TLD comum seguidos de caminho opcional.
# A lista de TLDs evita confundir números ("50.000") com domínios.
URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|org|net|br|pt|gov|edu|info|io|ly|me|tv|co|news|blog|site)\b(?:/\S*)?",
    flags=re.IGNORECASE,
)

# Faixas Unicode de emoji/pictogramas (inclui bandeiras, seletores de variação e ZWJ).
EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # pictogramas, emoticons, transporte, suplementos
    "\U00002600-\U000027BF"  # símbolos diversos e dingbats
    "\U00002B00-\U00002BFF"  # setas e símbolos diversos
    "\U0001F1E6-\U0001F1FF"  # indicadores regionais (bandeiras)
    "\U0000FE0F\U0000200D\U000020E3"  # seletor de variação, ZWJ, keycap
    "\U000E0020-\U000E007F"  # tags (bandeiras de subdivisões)
    "]",
    flags=re.UNICODE,
)

_WS_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]|_", flags=re.UNICODE)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def light_normalize(text: str | None) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = strip_accents(t)
    return _WS_RE.sub(" ", t).strip()


def remove_urls(text: str) -> str:
    return URL_RE.sub(" ", text)


def dedup_normalize(text: str | None) -> str:
    """Forma canônica usada para igualdade exata, prefixos e shingles de quase-duplicatas."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = URL_RE.sub(" ", t)
    t = EMOJI_RE.sub(" ", t)
    t = strip_accents(t)
    t = _NON_WORD_RE.sub(" ", t)
    return _WS_RE.sub(" ", t).strip()


def tokens(normalized: str) -> list[str]:
    return normalized.split() if normalized else []
