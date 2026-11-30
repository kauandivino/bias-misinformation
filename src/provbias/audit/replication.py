"""Reconciliação com o FakenewsBR publicado (Mariano et al., DSW 2026).

Reproduz a LÓGICA de contagem do pipeline ``fakenews-br-data`` (commit 93b2474, lido mas NÃO
executado) sobre as mesmas fontes fixadas, sob dois cenários:

  A — "código publicado": versões processadas do HF (COVID19.BR, Fake.br, MuMiN-PT) +
      FakeWhatsApp (coluna ``text``) + LLM4BR (coluna ``text``) + Selau (fakes.csv, true.csv);
  B — "raw + processado": A + as versões ``*_raw`` do HF, ingeridas como arquivos distintos
      (o pipeline publicado ingere TODO .csv/.parquet presente em data/raw).

Regras replicadas: escolha da coluna de texto (``pick_first``), mapeamento de rótulos, remoção de
URLs, ``text_clean`` (sem emojis, sem aspas externas, sem acentos, minúsculas, espaços), descarte de
rótulos fora de {fake,true}, deduplicação exata de ``text_clean`` DENTRO de cada arquivo
(dataset_name = nome do arquivo) e ``too_short`` (< min_tokens). URLs e emojis são removidos com as
nossas expressões regulares (o original usa URLExtract/demoji), então pequenas diferenças são
esperadas; diferenças grandes indicam composição diferente.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from provbias.data.acquire import extracted_dir
from provbias.paths import Paths
from provbias.text.normalize import EMOJI_RE, URL_RE, strip_accents

_OUTER_QUOTES = re.compile(r'^(["“”\'‘’])(.*)(["“”\'‘’])$', flags=re.S)
_WS = re.compile(r"\s+")

LABEL_MAP = {"falso": "fake", "falsa": "fake", "fake": "fake", "false": "fake", "1": "fake",
             "verdadeiro": "true", "verdadeira": "true", "real": "true", "true": "true", "0": "true"}


def fnbr_text_clean(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    t = URL_RE.sub("", text).strip()
    t = EMOJI_RE.sub("", t)
    t = _OUTER_QUOTES.sub(r"\2", t.strip())
    t = strip_accents(t).lower()
    t = _WS.sub(" ", t).strip()
    return t


def _hf(paths: Paths, sources: dict, name: str) -> pd.DataFrame:
    f = next(x for x in sources["hf_pfc"]["files"] if x["name"] == name)
    df = pd.read_parquet(paths.raw / f["dest"])
    return pd.DataFrame({"text": df["text_no_url"], "label": df["label"].astype(str)})


def _files(paths: Paths, sources: dict, scenario: str) -> list[tuple[str, str, pd.DataFrame]]:
    """(source_id, dataset_name_no_pipeline, frame[text,label]) por arquivo ingerido."""
    out = [
        ("covid19br", "COVID19.BR", _hf(paths, sources, "covid19br_processed")),
        ("fakebr", "Fake.br", _hf(paths, sources, "fakebr_processed")),
        ("mumin_pt", "MuMiN-PT", _hf(paths, sources, "mumin_processed")),
    ]
    if scenario == "B":
        out += [
            ("covid19br", "COVID19.BR_raw", _hf(paths, sources, "covid19br_raw")),
            ("fakebr", "Fake.br_raw", _hf(paths, sources, "fakebr_raw")),
            ("mumin_pt", "MuMiN-PT_raw", _hf(paths, sources, "mumin_raw")),
        ]
    fw = pd.read_csv(paths.raw / sources["fakewhatsapp_br"]["files"][0]["dest"], low_memory=False)
    out.append(("fakewhatsapp_br", "FakeWhatsApp.BR_2018",
                pd.DataFrame({"text": fw["text"], "label": fw["misinformation"].astype(str)})))
    llm = pd.read_csv(paths.raw / sources["llm4br300"]["files"][0]["dest"])
    lab = next(c for c in llm.columns if c.lower().startswith("r") and "tulo" in c.lower())
    out.append(("llm4br300", "LLM4BR_300", pd.DataFrame({"text": llm["text"], "label": llm[lab].astype(str)})))
    ex = extracted_dir(paths, sources["selau_pfn"]["files"][0])
    for fname in ("fakes.csv", "true.csv"):
        d = pd.read_csv(ex / fname)
        out.append(("selau_pfn", fname.removesuffix(".csv"),
                    pd.DataFrame({"text": d["text"], "label": d["label"].astype(str)})))
    return out


def _process(frame: pd.DataFrame, min_tokens: int) -> pd.DataFrame:
    d = frame.copy()
    d["label"] = d["label"].str.strip().str.lower().map(LABEL_MAP)
    d = d[d["label"].isin(["fake", "true"]) & d["text"].notna()].copy()
    d["text_clean"] = d["text"].map(fnbr_text_clean)
    d = d[d["text_clean"].notna()]
    d = d[~d["text_clean"].duplicated(keep="first")]
    d = d[d["text_clean"].str.split().str.len() >= min_tokens]
    return d


def replicate(paths: Paths, sources: dict, reported: dict[str, dict[str, int]],
              min_tokens: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_scenario: dict[str, dict[str, pd.DataFrame]] = {}
    for scen in ("A", "B"):
        frames: dict[str, list[pd.DataFrame]] = {}
        for src, dname, fr in _files(paths, sources, scen):
            p = _process(fr, min_tokens)
            p["dataset_name"] = dname
            frames.setdefault(src, []).append(p)
        per_scenario[scen] = {s: pd.concat(v, ignore_index=True) for s, v in frames.items()}

    rows = []
    for src, rep in reported.items():
        row = {"source": src, "reported_fake": rep["fake"], "reported_true": rep["true"]}
        for scen in ("A", "B"):
            vc = per_scenario[scen][src]["label"].value_counts()
            row[f"{scen}_fake"] = int(vc.get("fake", 0))
            row[f"{scen}_true"] = int(vc.get("true", 0))
            row[f"{scen}_abs_diff"] = abs(row[f"{scen}_fake"] - rep["fake"]) + abs(row[f"{scen}_true"] - rep["true"])
        rows.append(row)
    counts = pd.DataFrame(rows)
    tot = counts.drop(columns="source").sum()
    counts.loc[len(counts)] = {"source": "TOTAL", **tot.to_dict()}

    # Duplicatas entre versões que o cenário B deixaria no corpus publicado
    dup_rows = []
    for src in ("fakebr", "covid19br", "mumin_pt"):
        d = per_scenario["B"][src]
        g = d.groupby("text_clean")
        multi = g.filter(lambda x: x["dataset_name"].nunique() > 1)
        n_texts = multi["text_clean"].nunique()
        conflict = multi.groupby("text_clean")["label"].nunique()
        dup_rows.append({
            "source": src,
            "rows_in_B": len(d),
            "texts_present_in_both_versions": int(n_texts),
            "redundant_rows_from_double_ingestion": int(len(multi) - n_texts),
            "texts_with_label_conflict_across_versions": int((conflict > 1).sum()),
        })
    dups = pd.DataFrame(dup_rows)
    return counts, dups
