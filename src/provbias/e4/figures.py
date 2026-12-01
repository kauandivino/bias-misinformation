"""Figuras do adendo A2 (só leem tabelas já calculadas).

Convenções: uma cor fixa por tarefa em todos os painéis (a cor segue a entidade), um eixo por
painel (escalas diferentes vão para painéis diferentes), faixa = IC 95%, grade discreta.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# paleta categórica de referência (ordem fixa; validada para daltonismo na skill de visualização)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TASK_COLOR = {"src6": SLOTS[0], "prov5": SLOTS[1], "genre3": SLOTS[2], "pair": SLOTS[3], "control": "#8a8a8a",
              "veracity": SLOTS[0], "b4r": SLOTS[1], "b2r": SLOTS[2], "psr_b4r": SLOTS[1], "psr_b2r": SLOTS[2],
              "selectivity": SLOTS[5]}
TASK_LABEL = {"src6": "fonte (6)", "prov5": "proveniência (5, E1)", "genre3": "gênero (3)",
              "pair": "par COVID19.BR × FakeWhatsApp.BR", "control": "controle (rótulos embaralhados)",
              "veracity": "sonda-detector (rótulo)", "b4r": "B4r (permutação intrafonte)",
              "b2r": "B2r (prior esperado da fonte)", "psr_b4r": "PSR com B4r", "psr_b2r": "PSR com B2r"}


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path


def _panel(ax, m: pd.DataFrame, tasks: list[str], metric: str, title: str, ylabel: str) -> None:
    for t in tasks:
        d = m[(m["task"] == t) & (m["metric"] == metric)].sort_values("layer")
        if d.empty:
            continue
        c = TASK_COLOR[t]
        ax.fill_between(d["layer"], d["ci_low"], d["ci_high"], color=c, alpha=0.18, lw=0)
        ax.plot(d["layer"], d["point"], color=c, lw=1.6, marker="o", ms=4, label=TASK_LABEL[t],
                ls="--" if t == "control" else "-")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("camada (0 = embeddings; 12 = última)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(0, 13, 2))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="best")


def fig_probe_layers(metrics: pd.DataFrame, path: Path) -> Path:
    levels = [lv for lv in ("L0", "L4") if lv in set(metrics["level"])]
    has_ver = ((metrics["level"] == "L0") & (metrics["task"] == "veracity")).any()
    n = len(levels) + (2 if has_ver else 0)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    axes = axes[0]
    k = 0
    for lv in levels:
        _panel(axes[k], metrics[metrics["level"] == lv], ["src6", "prov5", "genre3", "pair", "control"], "macro_f1",
               f"Identificação da proveniência — {lv}", "macro-F1 (RG agrupado)")
        axes[k].set_ylim(0, 1.02)
        k += 1
    if has_ver:
        m0 = metrics[metrics["level"] == "L0"]
        _panel(axes[k], m0, ["veracity", "b4r", "b2r"], "auroc", "Veracidade e proveniência — L0", "AUROC (RG agrupado)")
        _panel(axes[k + 1], m0, ["psr_b4r", "psr_b2r"], "auroc", "Fração alcançável só com proveniência — L0",
               "PSR (AUROC)")
    return _save(fig, path)
