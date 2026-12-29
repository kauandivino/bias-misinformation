"""Escore sintético do controle positivo: AUROC no alvo e nenhum sinal além do rótulo."""

import numpy as np

from provbias.eval.metrics import auroc
from provbias.exploratory.a7_ceiling import synthetic_score


def test_synthetic_score_hits_target_auc_and_is_noise_given_label():
    rng = np.random.default_rng(0)
    y = (rng.random(40_000) < 0.3).astype(int)
    x = y + rng.normal(size=y.size)
    for target in (0.64, 0.79, 0.97):
        z = synthetic_score(y, target, rng)
        assert abs(auroc(y, z) - target) < 0.01
        assert max(abs(np.corrcoef(x[y == c], z[y == c])[0, 1]) for c in (0, 1)) < 0.04
