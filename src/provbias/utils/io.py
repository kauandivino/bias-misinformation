"""E/S determinística: parquet, JSON e tabelas (CSV + Markdown) para os resultados."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    ensure_parent(path)
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    raise TypeError(f"Não serializável em JSON: {type(o)}")


def _stringify_keys(obj: Any) -> Any:
    """Chaves não-string (ex.: ``True`` vindo de YAML) viram string — ordenação estável e sem falha."""
    if isinstance(obj, dict):
        return {str(k): _stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_stringify_keys(v) for v in obj]
    return obj


def write_json(obj: Any, path: Path) -> Path:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(_stringify_keys(obj), fh, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default)
        fh.write("\n")
    return path


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _fmt(v: Any, floatfmt: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        return format(float(v), floatfmt)
    return str(v).replace("|", "\\|").replace("\n", " ")


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> str:
    """Tabela Markdown sem dependências externas."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, floatfmt) for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, base: Path, floatfmt: str = ".3f", index: bool = False) -> list[Path]:
    """Grava ``base.csv`` (máquina) e ``base.md`` (leitura humana / redação)."""
    ensure_parent(base)
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    (df.reset_index() if index else df).to_csv(csv_path, index=False, lineterminator="\n")
    # newline="\n": bytes idênticos em qualquer SO (sem isso, o Windows grava CRLF e os hashes divergem)
    md_path.write_text(to_markdown(df, floatfmt=floatfmt, index=index), encoding="utf-8", newline="\n")
    return [csv_path, md_path]
