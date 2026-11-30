"""Léxicos de marcadores de proveniência (v0).

Os padrões são aplicados sobre ``light_normalize(text)`` (minúsculas, sem acentos, pontuação
mantida). Objetivo: ALTA PRECISÃO para auditoria; o recall é desconhecido e será estimado por
amostragem manual (ver projeto/decisoes). Expandir com os termos discriminativos do Estudo E1.
"""

from __future__ import annotations

import re

from provbias.text.normalize import light_normalize

# Linguagem de veredito/desmentido típica de checadores (metatexto de checagem).
FACTCHECK_VERDICT = [
    r"#\s?fake\b",
    r"\be (?:falso|falsa|fake|enganoso|enganosa|boato|mentira)\b",
    r"\b(?:e|eh) falso que\b",
    r"\bnao e verdade que\b",
    r"\bverdadeiro ou falso\b",
    r"\bfalso\s*[:!]",
    r"\bboato\b",
    r"\bdesmentid[oa]s?\b",
    r"\bcheca(?:gem|mos|do|da)\b",
    r"\bverificamos\b",
    r"\bfato ou fake\b",
    r"\bfalsa informacao\b",
    r"\binformacao falsa\b",
    r"\bconteudo (?:falso|enganoso)\b",
    r"\bmontagem\b",
    r"\bsem evidencias?\b",
    r"\bconfirma-se\s*\?",
]

# Nomes de agências de checagem e veículos (proveniência explícita no texto).
FACTCHECKERS = [
    r"\bagencia lupa\b", r"\blupa\b", r"\baos fatos\b", r"\bboatos\.org\b", r"\be-farsas\b",
    r"\bcomprova\b", r"\bestadao verifica\b", r"\bafp checamos\b", r"\buol confere\b",
    r"\bpoligrafo\b", r"\bobservador\b", r"\bfato ou fake\b",
]
OUTLETS = [
    r"\bg1\b", r"\bfolha\b", r"\bestadao\b", r"\buol\b", r"\bglobo\b", r"\bcorreio braziliense\b",
    r"\bextra\b", r"\breuters\b", r"\bagencia brasil\b",
]

# Moldura narrativa de checador ("circula nas redes...").
FACTCHECK_FRAMING = [
    r"\bcircula(?:m)? nas redes\b",
    r"\bpublicac(?:ao|oes) (?:nas redes|que circula|viral)\b",
    r"\bviraliz(?:ou|am|a)\b",
    r"\bpost(?:agem)? (?:no|do) (?:facebook|instagram|twitter|x|tiktok|whatsapp)\b",
    r"\busuarios (?:compartilham|afirmam)\b",
    r"\bmensagem que circula\b",
    r"\bem video,\b",
]

# Convenções editoriais de citação usadas por checadores ao transcrever falas: "(...)" e "[...]".
QUOTE_EDITING = [r"\(\s?\.\.\.\s?\)", r"\[[^\]]{1,80}\]"]

# Marcadores de mensageria / redes (gênero WhatsApp/redes).
PLATFORM_MARKERS = [
    r"\bencaminhad[oa]\b", r"\bencaminhe\b", r"\bcompartilhe\b", r"\brepass(?:e|em)\b",
    r"\bdivulgue\b", r"\burgente\b", r"\bvejam?\b", r"\bassistam?\b",
]

_COMPILED: dict[str, re.Pattern] = {}


def _compile(name: str, patterns: list[str]) -> re.Pattern:
    if name not in _COMPILED:
        _COMPILED[name] = re.compile("|".join(f"(?:{p})" for p in patterns))
    return _COMPILED[name]


LEXICONS: dict[str, list[str]] = {
    "factcheck_verdict": FACTCHECK_VERDICT,
    "factcheckers": FACTCHECKERS,
    "outlets": OUTLETS,
    "factcheck_framing": FACTCHECK_FRAMING,
    "quote_editing": QUOTE_EDITING,
    "platform_markers": PLATFORM_MARKERS,
}


def count_matches(text: str | None, lexicon: str, normalized: bool = False) -> int:
    t = text if normalized else light_normalize(text)
    if not t:
        return 0
    return len(_compile(lexicon, LEXICONS[lexicon]).findall(t))


def lexicon_flags(text: str | None) -> dict[str, int]:
    t = light_normalize(text)
    return {f"lex_{name}": count_matches(t, name, normalized=True) for name in LEXICONS}
