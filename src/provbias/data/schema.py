"""Esquema canônico do corpus integrado (uma linha por instância)."""

from __future__ import annotations

import pandas as pd

LABELS = ("fake", "true")

GENRES = ("news_article", "whatsapp_message", "factcheck_claim", "social_post")

# coluna -> (dtype pandas, descrição). A descrição vira documentação (docs gerada na auditoria).
SCHEMA: dict[str, tuple[str, str]] = {
    "rid": ("string", "Identificador estável: '<fonte>:<id na fonte>'."),
    "source": ("string", "Corpus de origem (id canônico; ver configs/sources.yaml)."),
    "label": ("string", "Rótulo de veracidade da fonte original: 'fake' | 'true'."),
    "text": ("string", "Texto principal (ver decisão sobre campos de texto)."),
    "text_alt": ("string", "Versão alternativa do mesmo item (ex.: texto completo do Fake.br)."),
    "text_alt_kind": ("string", "Natureza de text_alt."),
    "genre": ("string", "Gênero textual observado: news_article | whatsapp_message | factcheck_claim | social_post."),
    "publisher": ("string", "Veículo/verificador de origem, quando recuperável (domínio ou nome)."),
    "language_variety": ("string", "pt-BR | pt-PT (inferida pelo verificador) | unknown."),
    "date": ("string", "Data ISO (AAAA-MM-DD) quando disponível."),
    "date_kind": ("string", "Semântica da data: publication | first_seen_message | claim_review."),
    "orig_id": ("string", "Identificador do item na fonte (arquivo/linha/ID)."),
    "orig_file": ("string", "Arquivo de origem (caminho relativo em data/raw)."),
    "orig_order": ("int64", "Ordem do item na fonte (desempate determinístico)."),
    "orig_split": ("string", "Partição upstream, se houver (não usada nos nossos protocolos)."),
    "label_alt": ("string", "Rótulo alternativo de versão reanotada upstream (Gomes et al. 2025), se houver."),
    "pair_id": ("string", "Par alinhado falsa/verdadeira (Fake.br)."),
    "extra": ("string", "JSON com metadados específicos da fonte."),
}

COLUMNS = list(SCHEMA)


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Garante colunas/ordem/dtypes do esquema e valida invariantes básicas."""
    out = df.copy()
    for col, (dtype, _) in SCHEMA.items():
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = out[col].astype(dtype) if dtype != "int64" else out[col].astype("int64")
    out = out[COLUMNS]
    validate(out)
    return out


def validate(df: pd.DataFrame) -> None:
    problems = []
    if df["rid"].isna().any():
        problems.append("rid nulo")
    if df["rid"].duplicated().any():
        dups = df.loc[df["rid"].duplicated(), "rid"].head(5).tolist()
        problems.append(f"rid duplicado (ex.: {dups})")
    bad = set(df["label"].dropna().unique()) - set(LABELS)
    if bad or df["label"].isna().any():
        problems.append(f"rótulos inválidos: {bad or 'nulos'}")
    badg = set(df["genre"].dropna().unique()) - set(GENRES)
    if badg:
        problems.append(f"gêneros inválidos: {badg}")
    if df["text"].isna().any():
        problems.append("texto nulo")
    if problems:
        raise ValueError("Esquema violado: " + "; ".join(problems))
