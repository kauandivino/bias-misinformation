import numpy as np
import pandas as pd

from provbias.experiments.ladder import apply_level, mask_entities, window


def test_levels_progressively_strip_markers():
    s = pd.Series(["URGENTE!! Veja https://x.com/a 😱 #FAKE @fulano (...) [eles] *negrito*"])
    assert "https" not in apply_level(s, "L1")[0]
    l2 = apply_level(s, "L2")[0]
    assert l2 == l2.lower() and "https" not in l2
    l3 = apply_level(s, "L3")[0]
    for marker in ("😱", "#", "@", "(...)", "[", "*"):
        assert marker not in l3
    l4 = apply_level(s, "L4")[0]
    assert "!" not in l4 and l4.split()[0] == "urgente"


def test_window_fixed_length_and_short_items_dropped():
    rng = np.random.default_rng(0)
    assert window("a b c", 5, rng) is None
    w = window(" ".join(str(i) for i in range(50)), 12, rng)
    assert len(w.split()) == 12
    out = apply_level(pd.Series(["curto demais", " ".join(["x"] * 30)]), "L5", w=12, seed=1)
    assert pd.isna(out[0]) and len(out[1].split()) == 12


def test_mask_entities():
    m = mask_entities("Ontem o Presidente Lula falou com 300 pessoas em Brasília.")
    assert "Lula" not in m and "Brasília" not in m and "300" not in m
    assert "Ontem" in m  # início de frase preservado
