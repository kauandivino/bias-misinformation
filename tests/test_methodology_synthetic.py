"""Validação da METODOLOGIA com verdade conhecida.

Dois mundos sintéticos:
  * atalho puro: o rótulo depende só da fonte (priors 90% vs 10%); o conteúdo é ruído.
    Esperado: PSR(B4) ≈ 1 — o detector não faz mais que identificar a fonte.
  * conteúdo puro: priors iguais (50%) nas duas fontes; o rótulo depende de uma palavra de conteúdo.
    Esperado: PSR(B4) ≈ 0 — nada do desempenho vem da proveniência.
Se estes testes falharem, a métrica principal do E2 não mede o que afirmamos.
"""

import numpy as np
import pandas as pd

from provbias.eval.metrics import auroc, psr, to_binary
from provbias.models.baselines import Majority, PermutedWithinSource
from provbias.models.linear import TfidfLogReg


def _world(kind: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vocab = [f"w{i}" for i in range(300)]
    rows = []
    for i in range(n):
        src = "A" if i % 2 == 0 else "B"
        marker = "alfa" if src == "A" else "beta"  # marca de proveniência
        if kind == "shortcut":
            label = "fake" if rng.uniform() < (0.9 if src == "A" else 0.1) else "true"
            content = []
        else:
            label = "fake" if rng.uniform() < 0.5 else "true"
            content = ["mentira"] if label == "fake" else ["fato"]
        words = list(rng.choice(vocab, size=12)) + [marker] + content
        rng.shuffle(words)
        rows.append({"rid": f"{kind}{i}", "source": src, "label": label, "text": " ".join(words)})
    return pd.DataFrame(rows)


def _psr_b4(kind: str) -> float:
    train, val, test = _world(kind, 2000, 1), _world(kind, 400, 2), _world(kind, 1000, 3)
    y = to_binary(test["label"])
    det = TfidfLogReg(features="word12", seed=0).fit(train, val)
    b4 = PermutedWithinSource(features="word12", seed=0).fit(train, val)
    b0 = Majority().fit(train, val)
    return psr(auroc(y, det.predict_proba(test)), auroc(y, b4.predict_proba(test)),
               auroc(y, b0.predict_proba(test)))


def test_psr_near_one_when_label_is_pure_provenance():
    assert _psr_b4("shortcut") > 0.85


def test_psr_near_zero_when_label_is_pure_content():
    assert abs(_psr_b4("content")) < 0.15
