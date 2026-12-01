"""E4.1 — sondagem camada a camada das médias do BERTimbau congelado (adendo A2).

Para cada nível de texto (L0; L4 só identificação), camada (0 = saída da camada de embeddings,
1–12 = camadas do transformer) e fold do RG:
- padronização (média 0, variância 1) ajustada SÓ no treino do fold, por camada;
- sonda ridge (``provbias.e4.ridge``) com ``alpha`` escolhido na validação do fold.

Tarefas
- identificação (macro-F1): ``src6`` (6 fontes), ``prov5`` (E1: MuMiN-PT+Selau = claims), ``genre3``
  (notícia / mensagem / alegação; LLM4BR-300 fora, por ter gênero misto), ``pair`` (COVID19.BR ×
  FakeWhatsApp.BR) e ``control`` (tarefa de controle: os rótulos de src6 embaralhados entre itens,
  fixos por item; Hewitt & Liang adaptado ao nível do documento);
- veracidade (AUROC, decomposto em pares dentro/entre fontes): ``veracity`` (sonda-detector, rótulo
  verdadeiro), ``b4r`` (rótulos permutados dentro da fonte com a MESMA permutação do B4 do A1) e
  ``b2r`` (regressão da taxa de falsas da fonte no treino: o "prior esperado" que o B2 estima).
As predições do teste dos 5 folds formam um conjunto agrupado (cada item uma vez).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from provbias.e4 import boot
from provbias.e4.common import a2_processed, a2_results
from provbias.e4.ridge import alpha_grid, fit_select
from provbias.eval import fast_bootstrap as FB
from provbias.eval.permutation import permute_within
from provbias.experiments.common import iter_folds, load_inputs
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

ID_TASKS = ("src6", "prov5", "genre3", "pair", "control")
VER_TASKS = ("veracity", "b4r", "b2r")


def control_labels(corpus: pd.DataFrame, master: int) -> pd.Series:
    """Tarefa de controle: rótulos de fonte embaralhados entre itens (mesma distribuição marginal)."""
    rng = np.random.default_rng(derive_seed(master, "a2", "control"))
    return pd.Series(corpus["source"].to_numpy()[rng.permutation(len(corpus))], index=corpus.index)


def id_target(df: pd.DataFrame, task: str, cfg: dict[str, Any], control: pd.Series) -> pd.Series:
    """Alvo de uma tarefa de identificação, indexado como ``df``; itens fora da tarefa saem."""
    if task == "src6":
        return df["source"]
    if task == "prov5":
        return df["source"].map(lambda s: cfg["class_map"].get(s, s))
    if task == "genre3":
        g = {s: k for k, srcs in cfg["genre_groups"].items() for s in srcs}
        return df["source"].map(g).dropna()
    if task == "pair":
        return df.loc[df["source"].isin(cfg["pair"]), "source"]
    if task == "control":
        return control.loc[df.index]
    raise ValueError(task)


def _layers(paths: Paths, rep: str, level: str) -> tuple[np.ndarray, pd.Series]:
    d = paths.root / "data" / "processed" / "embeddings" / rep
    a = np.load(d / f"{level}_layers.npy")
    idx = pd.read_parquet(d / f"{level}_index.parquet")
    return a, pd.Series(np.arange(len(idx)), index=idx["rid"].to_numpy())


def run_probes(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    a2 = params["a2"]
    rep, cfg = a2["representation"], a2["probe"]
    master = int(params["seed"])
    exps = alpha_grid(**cfg["alpha_exponents"])
    corpus, splits = load_inputs(paths)
    control = control_labels(corpus, master)
    frames, sel = [], []
    for level, tasks in cfg["levels"].items():
        A, row = _layers(paths, rep, level)
        d = corpus[corpus.index.isin(row.index)]
        folds = list(iter_folds(d, splits, "RG"))
        n_layers = A.shape[1]
        for layer in range(n_layers):
            X = A[:, layer, :]
            for fold, tr, va, te in folds:
                sc = StandardScaler().fit(X[row.loc[tr.index].to_numpy()].astype(np.float64))

                def z(frame, sc=sc, X=X, row=row):
                    return sc.transform(X[row.loc[frame.index].to_numpy()].astype(np.float64))

                ztr, zva, zte = z(tr), z(va), z(te)
                pos = {k: pd.Series(np.arange(len(f)), index=f.index) for k, f in (("tr", tr), ("va", va), ("te", te))}
                out = pd.DataFrame({"level": level, "layer": layer, "fold": fold, "rid": te["rid"].to_numpy()})
                for task in tasks:
                    if task in ID_TASKS:
                        ys = [id_target(f, task, cfg, control) for f in (tr, va, te)]
                        xs = [m[pos[k].loc[y.index].to_numpy()] for m, k, y in zip((ztr, zva, zte), ("tr", "va", "te"),
                                                                                    ys, strict=True)]
                        r = fit_select(xs[0], ys[0].to_numpy(), xs[1], ys[1].to_numpy(), xs[2], "classify", exps)
                        col = pd.Series(r["pred"], index=ys[2].index).reindex(te.index)
                        out[task] = col.to_numpy(dtype=object)
                    else:
                        y_tr, y_va = (tr["label"] == "fake").astype(int).to_numpy(), (va["label"] == "fake").astype(int).to_numpy()
                        kind, weights = "auroc", "balanced"
                        if task == "b4r":  # mesma sequência do B4 do A1 (semente do fold do E2 principal)
                            rng = np.random.default_rng(derive_seed(master, "e2", "main", "RG", fold))
                            y_tr = (permute_within(tr["label"].to_numpy(), tr["source"].to_numpy(), rng) == "fake").astype(int)
                            y_va = (permute_within(va["label"].to_numpy(), va["source"].to_numpy(), rng) == "fake").astype(int)
                        elif task == "b2r":
                            prior = tr.groupby("source")["label"].apply(lambda s: float((s == "fake").mean()))
                            y_tr, y_va = tr["source"].map(prior).to_numpy(), va["source"].map(prior).to_numpy()
                            kind, weights = "neg_mse", None
                        r = fit_select(ztr, y_tr, zva, y_va, zte, kind, exps, weights=weights)
                        out[task] = r["pred"].astype(float)
                    sel.append({"level": level, "layer": layer, "fold": fold, "task": task, "exponent": r["exponent"],
                                "edge": r["edge"], "val_best": float(np.nanmax(r["val_scores"]))})
                frames.append(out)
            log.info("A2 sondas %s camada %d concluída", level, layer)
    preds = pd.concat(frames, ignore_index=True)
    selection = pd.DataFrame(sel)
    pdir = a2_processed(paths, rep, "probe", exploratory)
    written = [write_parquet(preds, pdir / "probe_predictions.parquet")]
    out_dir = a2_results(paths, rep, "probe", exploratory)
    written += write_table(selection, out_dir / "probe_selection")
    w2, notes = probe_metrics(paths, params, preds, exploratory)
    edge = selection.groupby("task")["edge"].mean().round(4).to_dict()
    return written + w2, {**notes, "edge_share_by_task": edge}


# --------------------------------------------------------------------------------- métricas
def probe_metrics(paths: Paths, params: dict[str, Any], preds: pd.DataFrame, exploratory: bool = False
                  ) -> tuple[list, dict]:
    """Métricas agrupadas (RG) com IC 95% (bootstrap fonte × rótulo; MESMAS reamostras para todas as
    camadas e tarefas de um nível, o que torna pareados os contrastes entre camadas)."""
    a2 = params["a2"]
    rep, cfg = a2["representation"], a2["probe"]
    master, nb = int(params["seed"]), int(a2["n_boot"])
    corpus, _ = load_inputs(paths)
    control = control_labels(corpus, master)
    rows, reps_store = [], {}
    for level in cfg["levels"]:
        p = preds[preds["level"] == level]
        base = p[p["layer"] == p["layer"].min()].set_index("rid")
        items = corpus.loc[base.index]
        W = FB.stratified_weights((items["source"] + "|" + items["label"]).to_numpy(), nb,
                                  derive_seed(master, "a2", "probe", level))
        y = (items["label"] == "fake").astype(int).to_numpy()
        for layer, g in p.groupby("layer"):
            g = g.set_index("rid").loc[base.index]
            for task in cfg["levels"][level]:
                if task in ID_TASKS:
                    truth = id_target(items, task, cfg, control)
                    m = base.index.isin(truth.index)
                    t = truth.reindex(base.index)[m].to_numpy()
                    pr = g.loc[m, task].to_numpy()
                    classes = sorted(set(t))
                    rv = boot.macro_f1_replicates(t, pr, classes, W[:, m])
                    pt = boot.macro_f1_point(t, pr, classes)
                    reps_store[(level, layer, task, "macro_f1")] = rv
                    rows.append({"level": level, "layer": layer, "task": task, "metric": "macro_f1", "point": pt,
                                 "n": int(m.sum()), "k": len(classes)})
                else:
                    dec = boot.AucDecomposition(y, g[task].to_numpy(float), items["source"].to_numpy())
                    pt, rv = dec.point(), dec.replicates(W)
                    for k in ("auroc", "auc_within", "auc_between"):
                        reps_store[(level, layer, task, k)] = rv[k]
                        rows.append({"level": level, "layer": layer, "task": task, "metric": k, "point": pt[k],
                                     "n": len(y), "k": 2})
            # derivados por camada: seletividade (H5a·C) e PSR da sonda
            if {"src6", "control"} <= set(cfg["levels"][level]):
                a, b = (reps_store[(level, layer, t, "macro_f1")] for t in ("src6", "control"))
                reps_store[(level, layer, "selectivity", "macro_f1")] = a - b
                pa = {r["task"]: r["point"] for r in rows
                      if (r["level"], r["layer"], r["metric"]) == (level, layer, "macro_f1")}
                rows.append({"level": level, "layer": layer, "task": "selectivity", "metric": "macro_f1",
                             "point": pa["src6"] - pa["control"], "n": len(y), "k": 6})
            if {"veracity", "b4r", "b2r"} <= set(cfg["levels"][level]):
                pts = {r["task"]: r["point"] for r in rows if (r["level"], r["layer"], r["metric"]) == (level, layer, "auroc")}
                for prov in ("b4r", "b2r"):
                    num, den = reps_store[(level, layer, prov, "auroc")] - 0.5, reps_store[(level, layer, "veracity", "auroc")] - 0.5
                    reps_store[(level, layer, f"psr_{prov}", "auroc")] = np.where(den > 1e-6, num / den, np.nan)
                    d0 = pts["veracity"] - 0.5
                    rows.append({"level": level, "layer": layer, "task": f"psr_{prov}", "metric": "auroc",
                                 "point": (pts[prov] - 0.5) / d0 if d0 > 1e-6 else np.nan, "n": len(y), "k": 2})
    metrics = pd.DataFrame(rows)
    lo_hi = [boot.ci(reps_store[(r.level, r.layer, r.task, r.metric)]) for r in metrics.itertuples()]
    metrics["ci_low"], metrics["ci_high"] = [x[0] for x in lo_hi], [x[1] for x in lo_hi]

    # contrastes pré-especificados: última camada − camada 0 (mesmas reamostras)
    con = []
    for (level, task, metric), g in metrics.groupby(["level", "task", "metric"]):
        lmin, lmax = int(g["layer"].min()), int(g["layer"].max())
        a = g.set_index("layer")["point"]
        dv = reps_store[(level, lmax, task, metric)] - reps_store[(level, lmin, task, metric)]
        lo, hi = boot.ci(dv)
        best = int(a.idxmax())
        con.append({"level": level, "task": task, "metric": metric, "layer_last": lmax, "layer_first": lmin,
                    "last": a[lmax], "first": a[lmin], "diff_last_minus_first": a[lmax] - a[lmin],
                    "ci_low": lo, "ci_high": hi, "argmax_layer": best, "max": a[best]})
    contrasts = pd.DataFrame(con)
    out_dir = a2_results(paths, rep, "probe", exploratory)
    written = write_table(metrics, out_dir / "probe_metrics")
    written += write_table(contrasts, out_dir / "probe_contrasts")
    from provbias.e4.figures import fig_probe_layers

    written.append(fig_probe_layers(metrics, out_dir / "fig_probe_layers.png"))
    md = ("# A2 / E4.1 — sondagem por camada (BERTimbau congelado)\n\n"
          "Sonda ridge; RG agrupado; IC 95% por bootstrap fonte × rótulo (mesmas reamostras em todas as camadas).\n\n"
          "## Contrastes pré-especificados (última camada − camada 0)\n\n" + to_markdown(contrasts)
          + "\n## Métricas por camada\n\n" + to_markdown(metrics))
    rp = out_dir / "probe_report.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    sel = metrics[(metrics["task"] == "selectivity")]
    summ = {}
    for level, g in sel.groupby("level"):
        b = g.loc[g["point"].idxmax()]
        summ[level] = {"max_selectivity": float(b["point"]), "layer": int(b["layer"]),
                       "ci": [float(b["ci_low"]), float(b["ci_high"])]}
    ctrl = metrics[(metrics["task"] == "control")]
    summary = {"selectivity": summ, "control_max_macro_f1": float(ctrl["point"].max()) if len(ctrl) else None}
    written.append(write_json(summary, out_dir / "probe_summary.json"))
    return written, summary
