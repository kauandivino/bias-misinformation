"""Figuras da comparação TF-IDF × embeddings congelados (adendo A1, R1). Só leem saídas gravadas."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPS = ["TF-IDF", "BERTimbau congelado"]
COLORS = {"TF-IDF": "#2471a3", "BERTimbau congelado": "#e67e22"}


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path


def fig_e1(e1_both: pd.DataFrame, path: Path) -> Path:
    d = e1_both[(e1_both["task"] == "prov5") & (e1_both["variant"] == "all")]
    levels = sorted(set(d.loc[d["rep"] == REPS[1], "level"]), key=lambda s: int(s[1:]))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.38
    for k, rep in enumerate(REPS):
        r = d[d["rep"] == rep].set_index("level").reindex(levels)
        ax.bar(np.arange(len(levels)) + (k - 0.5) * w, r["macro_f1_mean"], w, yerr=r["macro_f1_sd"].fillna(0),
               capsize=3, color=COLORS[rep], label=rep)
    ax.axhline(0.2, ls=":", c="k", lw=1, label="acaso (1/5)")
    ax.axhline(0.8, ls="--", c="#c0392b", lw=1, label="limiar H1a (L4)")
    ax.set_xticks(np.arange(len(levels)), levels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("macro-F1 (identificar a fonte, 5 classes)")
    ax.set_title("E1 — identificabilidade da proveniência por representação")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, path)


def fig_psr(psr_rg: pd.DataFrame, path: Path, metric: str = "auroc") -> Path:
    d = psr_rg[psr_rg["metric"] == metric].set_index("b_prov").loc[["B1", "B2", "B4"]]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    w = 0.38
    for k, (rep, col) in enumerate((("TF-IDF", "tfidf"), ("BERTimbau congelado", "emb"))):
        v = d[f"psr_{col}"].to_numpy()
        err = np.vstack([v - d[f"{col}_ci_low"].to_numpy(), d[f"{col}_ci_high"].to_numpy() - v])
        ax.bar(np.arange(3) + (k - 0.5) * w, v, w, yerr=err, capsize=3, color=COLORS[rep], label=rep)
    ax.axhline(0.5, ls="--", c="#c0392b", lw=1, label="limiar H2 (B4)")
    ax.set_xticks(np.arange(3), ["B1\nfonte declarada", "B2\nfonte inferida", "B4\npermutação intrafonte"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"PSR ({'AUROC' if metric == 'auroc' else 'macro-F1'}), RG agrupado")
    ax.set_title("E2 — fração do ganho do detector alcançável só com proveniência")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, path)


def fig_h3a(drops: pd.DataFrame, path: Path) -> Path:
    d = drops[drops["source"] != "MÉDIA"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.38
    for k, (rep, col) in enumerate((("TF-IDF", "drop_tfidf"), ("BERTimbau congelado", "drop_emb"))):
        ax.bar(np.arange(len(d)) + (k - 0.5) * w, d[col], w, color=COLORS[rep], label=rep)
    ax.axhline(0.15, ls="--", c="#c0392b", lw=1, label="limiar H3a (média)")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(np.arange(len(d)), d["source"])
    ax.set_ylabel("queda de macro-F1 (RG − LODO)")
    ax.set_title("E2 — custo de tirar a fonte do treino (mesmos itens)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, path)


def compare_figures(e1_both: pd.DataFrame, psr_rg: pd.DataFrame, drops: pd.DataFrame, out_dir: Path) -> list[Path]:
    return [fig_e1(e1_both, out_dir / "fig_e1_levels.png"), fig_psr(psr_rg, out_dir / "fig_psr.png"),
            fig_h3a(drops, out_dir / "fig_h3a.png")]
