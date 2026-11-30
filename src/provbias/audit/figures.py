"""Figuras do Estudo 0 (PNG, 150 dpi, prontas para rascunho de artigo)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from provbias.data.build import SOURCE_ORDER  # noqa: E402

_COLORS = {"fake": "#c0392b", "true": "#2471a3"}


def length_by_source_label(df: pd.DataFrame, path: Path) -> Path:
    srcs = [s for s in SOURCE_ORDER if s in set(df["source"])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    pos, data, cols = [], [], []
    for k, s in enumerate(srcs):
        for j, lab in enumerate(("fake", "true")):
            v = df.loc[(df["source"] == s) & (df["label"] == lab), "n_tokens_norm"].to_numpy()
            if v.size:
                pos.append(3 * k + j)
                data.append(np.log10(v + 1))
                cols.append(_COLORS[lab])
    bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], cols, strict=True):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks([3 * k + 0.5 for k in range(len(srcs))], srcs, rotation=15)
    ticks = [1, 10, 100, 1000, 5000]
    ax.set_yticks(np.log10(np.array(ticks) + 1), [str(t) for t in ticks])
    ax.set_ylabel("tokens (escala log)")
    ax.set_title("Comprimento por fonte e rótulo (vermelho = fake, azul = true)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def label_prior_by_source(df: pd.DataFrame, path: Path) -> Path:
    srcs = [s for s in SOURCE_ORDER if s in set(df["source"])]
    share = [float((df.loc[df["source"] == s, "label"] == "fake").mean()) for s in srcs]
    n = [int((df["source"] == s).sum()) for s in srcs]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(srcs, share, color="#7f8c8d")
    for b, k in zip(bars, n, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"n={k}", ha="center", fontsize=8)
    ax.axhline(float((df["label"] == "fake").mean()), ls="--", c="k", lw=1, label="média global")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P(fake | fonte)")
    ax.set_title("Prior de rótulo por fonte (corpus auditado)")
    ax.legend(loc="lower right", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
