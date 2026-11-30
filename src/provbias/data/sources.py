"""Carregadores por fonte -> esquema canônico.

Cada carregador lê APENAS arquivos já verificados pelo estágio ``acquire`` e documenta as escolhas
de campo. As escolhas metodológicas estão em projeto/decisoes/ (ADR 0003 — campos de texto e
versões das fontes). Nenhuma limpeza/deduplicação acontece aqui: isso é papel da auditoria, para que
o efeito de cada política seja mensurável.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from provbias.data.acquire import extracted_dir
from provbias.paths import Paths
from provbias.utils.logging import get_logger

log = get_logger(__name__)

_MONTHS_PT = {"janeiro": 1, "fevereiro": 2, "marco": 3, "março": 3, "abril": 4, "maio": 5, "junho": 6,
              "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12}
_RE_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?Z?)?$")
_RE_DMY = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})(?:\s+(\d{1,2})h(\d{2}))?$")
_RE_PT_LONG = re.compile(r"^(\d{1,2}) de ([a-zç]+) de (\d{4})$", flags=re.I)
DATE_MIN_YEAR, DATE_MAX_YEAR = 1990, 2030


def parse_date(value: Any) -> tuple[str | None, str | None]:
    """Converte para ISO (AAAA-MM-DD) e devolve o FORMATO de origem (o formato pode ser um artefato
    de proveniência: no Fake.br, falsas e verdadeiras usam formatos diferentes).

    Formatos: iso, iso_ts, dmy, dmy_time, dmy_short, pt_long ("24 de março de 2010").
    Anos fora de [1990, 2030] -> (None, "implausible"); não reconhecido -> (None, "unparsed").
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, None
    s = str(value).strip()
    if not s or s.lower() in {"none", "nan", "null"}:
        return None, None
    y = mth = d = None
    kind = "unparsed"
    if m := _RE_ISO.match(s):
        y, mth, d = int(m[1]), int(m[2]), int(m[3])
        kind = "iso_ts" if m[4] else "iso"
    elif m := _RE_DMY.match(s):
        d, mth, y = int(m[1]), int(m[2]), int(m[3])
        kind = "dmy_time" if m[4] else ("dmy_short" if len(m[3]) == 2 else "dmy")
        if len(m[3]) == 2:
            y += 2000
    elif m := _RE_PT_LONG.match(s):
        mon = _MONTHS_PT.get(m[2].lower())
        if mon:
            d, mth, y = int(m[1]), mon, int(m[3])
            kind = "pt_long"
    if y is None:
        return None, "unparsed"
    if not (DATE_MIN_YEAR <= y <= DATE_MAX_YEAR):
        return None, "implausible"
    try:
        return datetime(y, mth, d).date().isoformat(), kind
    except ValueError:
        return None, "invalid"


def domain_of(url: Any) -> str | None:
    if not isinstance(url, str) or not url.strip() or url.strip().lower() == "none":
        return None
    u = url.strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", u, flags=re.I):
        u = "http://" + u
    host = urlparse(u).netloc.lower()
    return host[4:] if host.startswith("www.") else (host or None)


def _json(d: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in d.items() if v is not None}, ensure_ascii=False, sort_keys=True)


def _rel(paths: Paths, p: Path) -> str:
    return p.resolve().relative_to(paths.raw.resolve()).as_posix()


def _file_cfg(sources: dict[str, Any], src_id: str, name: str) -> dict[str, Any]:
    for f in sources[src_id]["files"]:
        if f["name"] == name:
            return f
    raise KeyError(f"{src_id}/{name} não está em configs/sources.yaml")


# ----------------------------------------------------------------------------------------- Fake.br
def _read_txt(p: Path, enc_counter: Counter) -> str:
    """Lê UTF-8; se falhar, CP-1252 — e contabiliza (a codificação é relatada na auditoria)."""
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8")
        enc_counter["utf-8"] += 1
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
        enc_counter["cp1252"] += 1
    return text


def load_fakebr(paths: Paths, sources: dict[str, Any], text_version: str) -> pd.DataFrame:
    """Fake.br canônico (NILC/USP): pares alinhados 1..3600, texto completo e normalizado por par."""
    if text_version not in {"size_normalized", "full"}:
        raise ValueError(f"fakebr_text_version inválido: {text_version}")
    exdir = extracted_dir(paths, _file_cfg(sources, "fakebr", "corpus_archive"))
    tops = [d for d in exdir.iterdir() if d.is_dir()]
    if len(tops) != 1:
        raise RuntimeError(f"Esperava um diretório raiz em {exdir}, achei {tops}")
    root = tops[0]
    enc: Counter = Counter()
    rows = []
    missing_full: list[str] = []
    for label in ("fake", "true"):
        sn_dir = root / "size_normalized_texts" / label
        files = sorted(sn_dir.glob("*.txt"), key=lambda p: int(p.stem))
        for p in files:
            i = int(p.stem)
            full_p = root / "full_texts" / label / f"{i}.txt"
            meta_p = root / "full_texts" / f"{label}-meta-information" / f"{i}-meta.txt"
            size_norm = _read_txt(p, enc)
            # Na versão canônica, os números 697/1468 (normalizada) e 586/1607 (completa) não se
            # correspondem (itens distintos; verificado por conteúdo — ver auditoria E0). Para os
            # demais 3.598 números, as duas versões são o mesmo item (contenção de vocabulário >= 0,88).
            if full_p.exists() and meta_p.exists():
                full = _read_txt(full_p, enc)
                meta = _read_txt(meta_p, enc).splitlines()
            else:
                full, meta = None, []
                missing_full.append(f"{label}/{i}")
            author, link, category, date_raw = (meta + [None] * 4)[:4]
            date_iso, date_fmt = parse_date(date_raw)
            main, alt = (size_norm, full) if text_version == "size_normalized" else (full, size_norm)
            rows.append({
                "rid": f"fakebr:{label}:{i:04d}",
                "source": "fakebr",
                "label": label,
                "text": main,
                "text_alt": alt,
                "text_alt_kind": "full_text" if text_version == "size_normalized" else "size_normalized_text",
                "genre": "news_article",
                "publisher": domain_of(link),
                "language_variety": "pt-BR",
                "date": date_iso,
                "date_kind": "publication",
                "orig_id": f"{label}/{i}",
                "orig_file": _rel(paths, p),
                "orig_order": (0 if label == "fake" else 10_000) + i,
                "pair_id": f"fakebr:{i:04d}",
                "extra": _json({"author": author, "link": link, "category": category,
                                "date_raw_format": date_fmt, "full_text_available": full is not None}),
            })
    log.info("Fake.br: %d itens; codificações: %s; sem texto completo correspondente: %s",
             len(rows), dict(enc), missing_full)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ COVID19.BR e MuMiN-PT (HF)
def _load_hf_pair(paths: Paths, sources: dict[str, Any], source: str, raw_name: str, proc_name: str,
                  genre: str, language_variety: str) -> pd.DataFrame:
    raw_p = paths.raw / _file_cfg(sources, "hf_pfc", raw_name)["dest"]
    proc_p = paths.raw / _file_cfg(sources, "hf_pfc", proc_name)["dest"]
    raw = pd.read_parquet(raw_p)
    proc = pd.read_parquet(proc_p)
    # rótulo da versão processada (reanotada por Gomes et al. 2025) por igualdade exata de texto
    proc_labels = proc.groupby("text_no_url")["label"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "conflict")
    rows = []
    for i, r in enumerate(raw.itertuples(index=False)):
        text = r.text_no_url
        label_alt = proc_labels.get(text) if isinstance(text, str) else None
        rows.append({
            "rid": f"{source}:{i:05d}",
            "source": source,
            "label": str(r.label).strip().lower(),
            "text": text,
            "genre": genre,
            "language_variety": language_variety,
            "orig_id": str(i),
            "orig_file": _rel(paths, raw_p),
            "orig_order": i,
            "orig_split": getattr(r, "new_split", None),
            "label_alt": label_alt,
            "extra": _json({"in_processed_version": label_alt is not None}),
        })
    df = pd.DataFrame(rows)
    log.info("%s: %d itens (raw); %d casam com a versão processada", source, len(df), df["label_alt"].notna().sum())
    return df


def load_covid19br(paths: Paths, sources: dict[str, Any]) -> pd.DataFrame:
    return _load_hf_pair(paths, sources, "covid19br", "covid19br_raw", "covid19br_processed",
                         genre="whatsapp_message", language_variety="pt-BR")


def load_mumin_pt(paths: Paths, sources: dict[str, Any]) -> pd.DataFrame:
    # Textos são alegações redigidas por checadores (ClaimReview), não tweets; variedade desconhecida.
    return _load_hf_pair(paths, sources, "mumin_pt", "mumin_raw", "mumin_processed",
                         genre="factcheck_claim", language_variety="unknown")


# --------------------------------------------------------------------------- FakeWhatsApp.BR 2018
def load_fakewhatsapp(paths: Paths, sources: dict[str, Any]) -> pd.DataFrame:
    """Mensagens rotuladas (misinformation ∈ {0,1}); uma instância por texto único (exato)."""
    p = paths.raw / _file_cfg(sources, "fakewhatsapp_br", "messages_2018")["dest"]
    df = pd.read_csv(p, low_memory=False)
    df["_row"] = range(len(df))
    lab = df[df["misinformation"].isin([0, 1])].copy()
    conflicts = lab.groupby("text")["misinformation"].nunique()
    n_conf = int((conflicts > 1).sum())
    if n_conf:
        log.warning("FakeWhatsApp: %d textos com rótulos conflitantes na fonte (mantidos p/ auditoria)", n_conf)
    lab["_ts"] = pd.to_datetime(lab["timestamp"], errors="coerce")
    g = lab.groupby("text", sort=False)
    agg = g.agg(first_row=("_row", "min"), label_num=("misinformation", "first"),
                n_labels=("misinformation", "nunique"), n_rows=("_row", "size"),
                n_groups=("group", "nunique"), first_ts=("_ts", "min"), viral=("viral", "max")).reset_index()
    rows = []
    for r in agg.itertuples(index=False):
        rows.append({
            "rid": f"fakewhatsapp_br:{int(r.first_row):06d}",
            "source": "fakewhatsapp_br",
            "label": "fake" if int(r.label_num) == 1 else "true",
            "text": r.text,
            "genre": "whatsapp_message",
            "language_variety": "pt-BR",
            "date": None if pd.isna(r.first_ts) else r.first_ts.date().isoformat(),
            "date_kind": "first_seen_message",
            "orig_id": f"row{int(r.first_row)}",
            "orig_file": _rel(paths, p),
            "orig_order": int(r.first_row),
            "extra": _json({"n_rows": int(r.n_rows), "n_groups": int(r.n_groups), "viral": int(r.viral),
                            "label_conflict_in_source": bool(r.n_labels > 1)}),
        })
    out = pd.DataFrame(rows)
    log.info("FakeWhatsApp.BR: %d linhas rotuladas -> %d textos únicos", len(lab), len(out))
    return out


# --------------------------------------------------------------------------------- LLM4BR-300
def load_llm4br(paths: Paths, sources: dict[str, Any], text_field: str) -> pd.DataFrame:
    p = paths.raw / _file_cfg(sources, "llm4br300", "news_300")["dest"]
    df = pd.read_csv(p)
    label_col = next(c for c in df.columns if c.lower().startswith("r") and "tulo" in c.lower())
    if df["ID"].duplicated().any():
        raise ValueError("LLM4BR-300: coluna ID não é única")
    other = "text" if text_field == "Texto_Original" else "Texto_Original"
    rows = []
    for i, rec in enumerate(df.to_dict(orient="records")):
        lab_raw = str(rec[label_col]).strip().lower()
        label = {"falso": "fake", "real": "true"}[lab_raw]
        main, alt = rec[text_field], rec[other]
        rows.append({
            "rid": f"llm4br300:{int(rec['ID']):04d}",
            "source": "llm4br300",
            "label": label,
            "text": main,
            "text_alt": None if alt == main else alt,
            "text_alt_kind": "factcheck_article" if (alt != main and other == "text") else other,
            "genre": "news_article" if label == "true" else "social_post",
            "publisher": rec["Fonte"],
            "language_variety": "pt-BR",
            "orig_id": str(rec["ID"]),
            "orig_file": _rel(paths, p),
            "orig_order": i,
            "extra": _json({"media_type": rec["Tipo_Dado"], "topic": rec["Tematica"]}),
        })
    out = pd.DataFrame(rows)
    log.info("LLM4BR-300: %d itens (texto principal = %s)", len(out), text_field)
    return out


# ------------------------------------------------------------------ Selau (Kaggle) — alegações checadas
def load_selau(paths: Paths, sources: dict[str, Any], pt_pt_publishers: list[str]) -> pd.DataFrame:
    exdir = extracted_dir(paths, _file_cfg(sources, "selau_pfn", "kaggle_bundle_v1"))
    rows = []
    order = 0
    for fname, label, expected in (("fakes.csv", "fake", 1), ("true.csv", "true", 0)):
        p = exdir / fname
        df = pd.read_csv(p)
        if set(df["label"].unique()) != {expected}:
            raise ValueError(f"Selau {fname}: rótulos inesperados {df['label'].unique()}")
        stem = fname.removesuffix(".csv")
        for i, r in enumerate(df.itertuples(index=False)):
            publisher = r.publisher_site if isinstance(r.publisher_site, str) else None
            date_iso, date_fmt = parse_date(r.date)
            rows.append({
                "rid": f"selau_pfn:{stem}:{i:05d}",
                "source": "selau_pfn",
                "label": label,
                "text": r.text,
                "text_alt": r.title,
                "text_alt_kind": "factcheck_title",
                "genre": "factcheck_claim",
                "publisher": publisher,
                "language_variety": "pt-PT" if publisher in set(pt_pt_publishers) else "pt-BR",
                "date": date_iso,
                "date_kind": "claim_review",
                "orig_id": f"{stem}/{i}",
                "orig_file": _rel(paths, p),
                "orig_order": order,
                "extra": _json({"claimant": r.origin if isinstance(r.origin, str) else None,
                                "publisher_name": r.publisher_name if isinstance(r.publisher_name, str) else None,
                                "review_url": r.url, "date_raw_format": date_fmt}),
            })
            order += 1
    out = pd.DataFrame(rows)
    log.info("Selau: %d itens (%s)", len(out), out["label"].value_counts().to_dict())
    return out
