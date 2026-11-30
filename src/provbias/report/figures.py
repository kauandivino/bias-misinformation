"""Figuras de E1/E2 (apresentação). Não altera decisões: só lê as saídas já gravadas.

- e1_ladder.png        macro-F1 da tarefa prov5 ao longo da escada L0–L6 (média ± DP dos folds)
- e2_protocols.png     macro-F1 e AUROC por protocolo: detector F1 vs baselines de proveniência
- e2_h3a.png           mesmos itens: treinado COM a fonte (RG) vs SEM a fonte (LODO), por fonte
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROTOCOL_ORDER = ["R", "RG", "LODO", "LOPO", "WP", "IF", "T"]
MODEL_LABELS = {"B0": "B0 trivial", "B1": "B1 fonte declarada", "B2": "B2 fonte inferida",
                "B3": "B3 superficial", "B4": "B4 permutação intrafonte", "F1": "F1 detector (TF-IDF+LR)"}
MODEL_COLORS = {"B0": "#bdc3c7", "B1": "#e67e22", "B2": "#f5b041", "B3": "#a569bd", "B4": "#c0392b", "F1": "#2471a3"}


def e1_ladder(summary: pd.DataFrame, path: Path, support: float | None = 0.80) -> Path:
    d = summary[(summary["task"] == "prov5") & (summary["variant"] == "all")].copy()
    d["lvl"] = d["level"].str[1:].astype(int)
    d = d.sort_values("lvl")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.errorbar(d["level"], d["macro_f1_mean"], yerr=d["macro_f1_sd"].fillna(0), marker="o", capsize=3,
                color="#2471a3", label="prov5 (5 classes), média ± DP (5 folds)")
    ax.axhline(0.2, ls=":", c="k", lw=1, label="acaso (1/5)")
    if support is not None:
        ax.axhline(support, ls="--", c="#c0392b", lw=1, label=f"limiar H1a ({support:.2f}, em L4)")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("macro-F1 (identificar a fonte)")
    ax.set_xlabel("nível de normalização do texto")
    ax.set_title("E1 — a proveniência é recuperável só pelo texto?")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def e2_protocols(metrics: pd.DataFrame, path: Path) -> Path:
    models = [m for m in ["B0", "B1", "B2", "B3", "B4", "F1"] if m in set(metrics["model"])]
    protos = [p for p in PROTOCOL_ORDER if p in set(metrics["protocol"])]
    agg = metrics.groupby(["protocol", "model"])[["macro_f1", "auroc"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    width = 0.8 / len(models)
    for ax, metric in zip(axes, ["macro_f1", "auroc"], strict=True):
        for k, m in enumerate(models):
            vals = [agg.loc[(p, m), metric] if (p, m) in agg.index else np.nan for p in protos]
            ax.bar(np.arange(len(protos)) + (k - (len(models) - 1) / 2) * width, vals, width,
                   label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        ax.set_xticks(np.arange(len(protos)), protos)
        ax.set_title("macro-F1" if metric == "macro_f1" else "AUROC")
        ax.axhline(0.5, ls=":", c="k", lw=0.8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("média sobre folds")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("E2 — detector vs baselines de proveniência, por protocolo de avaliação")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def e2_h3a(per_source: pd.DataFrame, path: Path, metric: str = "macro_f1") -> Path:
    d = per_source[per_source["metric"] == metric].sort_values("diff", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(d))
    ax.hlines(y, d["ood_lodo"], d["id_rg"], color="#7f8c8d", lw=2)
    ax.scatter(d["id_rg"], y, color="#2471a3", zorder=3, label="fonte no treino (RG)")
    ax.scatter(d["ood_lodo"], y, color="#c0392b", zorder=3, label="fonte fora do treino (LODO)")
    for yi, (_, r) in zip(y, d.iterrows(), strict=True):
        ax.text(max(r["id_rg"], r["ood_lodo"]) + 0.01, yi, f"Δ={r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]",
                va="center", fontsize=7)
    ax.set_yticks(y, d["source"])
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("macro-F1 nos MESMOS itens" if metric == "macro_f1" else "AUROC nos MESMOS itens")
    ax.set_title("E2/H3a — quanto o detector perde quando a fonte sai do treino")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
