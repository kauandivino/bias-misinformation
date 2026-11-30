"""Inventário descritivo de artefatos por fonte x rótulo (Estudo 0).

Somente estatísticas DESCRITIVAS: nenhum modelo, nenhuma medida de quão bem um atributo prevê o
rótulo (isso é E2/E3, e só roda após o pré-registro).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from provbias.data.build import SOURCE_ORDER
from provbias.text.features import SURFACE_COLUMNS, surface_frame
from provbias.text.lexicons import LEXICONS


def _order(df: pd.DataFrame) -> pd.DataFrame:
    rank = {s: i for i, s in enumerate(SOURCE_ORDER)}
    return df.sort_values(["source", "label"], key=lambda c: c.map(rank) if c.name == "source" else c)


def length_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["source", "label"])
    t = g.agg(
        n=("rid", "size"),
        tokens_p25=("n_tokens_norm", lambda s: s.quantile(0.25)),
        tokens_median=("n_tokens_norm", "median"),
        tokens_p75=("n_tokens_norm", lambda s: s.quantile(0.75)),
        tokens_mean=("n_tokens_norm", "mean"),
        chars_median=("n_chars", "median"),
    ).reset_index()
    return _order(t)


def surface_table(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    d = pd.concat([df[["source", "label"]], feats], axis=1)
    count_cols = [c for c in SURFACE_COLUMNS if c.startswith("n_") and c not in ("n_chars", "n_tokens", "n_tokens_norm")]
    rate = d.groupby(["source", "label"])[count_cols].agg(lambda s: (s > 0).mean())
    rate.columns = [f"share_{c[2:]}" for c in rate.columns]
    means = d.groupby(["source", "label"])[["upper_ratio", "digit_ratio"]].mean()
    return _order(pd.concat([rate, means], axis=1).reset_index())


def lexicon_table(df: pd.DataFrame, feats_by_field: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for field, feats in feats_by_field.items():
        d = pd.concat([df[["source", "label"]], feats], axis=1)
        d = d[feats.notna().all(axis=1)]
        for (src, lab), grp in d.groupby(["source", "label"]):
            row = {"field": field, "source": src, "label": lab, "n": len(grp)}
            for name in LEXICONS:
                row[f"share_{name}"] = float((grp[f"lex_{name}"] > 0).mean())
            rows.append(row)
    t = pd.DataFrame(rows)
    return _order(t).sort_values(["field"], kind="stable")


def publisher_table(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    rows = []
    for (src, lab), grp in df.groupby(["source", "label"]):
        pub = grp["publisher"].dropna()
        shares = pub.value_counts(normalize=True)
        rows.append({
            "source": src, "label": lab, "n": len(grp),
            "share_with_publisher": len(pub) / len(grp),
            "n_publishers": int(pub.nunique()),
            "hhi": float((shares ** 2).sum()) if len(shares) else np.nan,  # concentração (1 = um só)
            "top_publishers": "; ".join(f"{k} ({v:.1%})" for k, v in shares.head(top).items()),
        })
    return _order(pd.DataFrame(rows))


def date_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (src, lab), grp in df.groupby(["source", "label"]):
        d = pd.to_datetime(grp["date"], errors="coerce").dropna()
        rows.append({
            "source": src, "label": lab, "n": len(grp), "date_coverage": len(d) / len(grp),
            "date_kind": ", ".join(sorted(grp["date_kind"].dropna().unique())),
            "min": d.min().date().isoformat() if len(d) else None,
            "p10": d.quantile(0.1).date().isoformat() if len(d) else None,
            "median": d.quantile(0.5).date().isoformat() if len(d) else None,
            "p90": d.quantile(0.9).date().isoformat() if len(d) else None,
            "max": d.max().date().isoformat() if len(d) else None,
        })
    return _order(pd.DataFrame(rows))


def year_counts(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(year=pd.to_datetime(df["date"], errors="coerce").dt.year).dropna(subset=["year"])
    t = d.pivot_table(index="year", columns=["source", "label"], values="rid", aggfunc="count", fill_value=0)
    t.columns = [f"{s}:{lab}" for s, lab in t.columns]
    return t.reset_index().astype({"year": int})


def categorical_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    t = df.pivot_table(index=["source", "label"], columns=col, values="rid", aggfunc="count", fill_value=0)
    return _order(t.reset_index())


def label_alt_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["label_alt"].notna()]
    t = d.groupby(["source", "label", "label_alt"]).size().rename("n").reset_index()
    return _order(t)


def extra_field_table(df: pd.DataFrame, source: str, key: str, top: int = 15) -> pd.DataFrame:
    d = df[df["source"] == source]
    vals = d["extra"].map(lambda s: json.loads(s).get(key) if isinstance(s, str) else None)
    t = pd.crosstab(vals.fillna("<ausente>"), d["label"])
    t["total"] = t.sum(axis=1)
    return t.sort_values("total", ascending=False).head(top).reset_index().rename(columns={"row_0": key})


def compute_features(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    feats_text = surface_frame(df["text"])
    alt = df["text_alt"].where(df["text_alt"].notna(), None)
    has_alt = alt.notna()
    feats_alt = pd.DataFrame(index=df.index, columns=feats_text.columns, dtype=float)
    if has_alt.any():
        feats_alt.loc[has_alt] = surface_frame(alt[has_alt].astype(str)).values
    return {"text": feats_text, "text_alt": feats_alt}
