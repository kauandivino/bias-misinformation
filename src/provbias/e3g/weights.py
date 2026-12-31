"""Pesos dos detectores ajustados: gravação na GPU e leitura depois, em qualquer máquina.

Cada pasta ``pesos/<id>/`` é autossuficiente para reconstruir o detector: ``weights.safetensors`` (encoder e cabeça, na melhor
época), ``config.json`` (arquitetura do encoder) e ``detector.json`` (como ler o texto, origem, semente e SHA-256).

    from provbias.e3g.weights import load_detector, score
    model, tok, info = load_detector("pesos/comp_RG_0")
    score(model, tok, info, ["texto 1", "texto 2"])          # P(falsa)

Os pesos vieram de textos das fontes, que não podem ser redistribuídos (ADR 0007): mantenha o repositório PRIVADO.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from provbias.a3.finetune import _atomic_save, build_detector, predict
from provbias.utils.hashing import sha256_file

FILE = "weights.safetensors"


def save_weights(model, d: Path, info: dict[str, Any], dtype: str = "fp16") -> dict[str, Any]:
    """``fp16`` ocupa metade do espaço (≈ 0,22 GB); ``fp32`` guarda os pesos exatos (≈ 0,44 GB)."""
    import torch
    from safetensors.torch import save_file

    kind = {"fp16": torch.float16, "fp32": torch.float32}[dtype]
    state = {k: (v.detach().to("cpu", kind) if v.is_floating_point() else v.detach().cpu()).contiguous().clone() for k, v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
        raise RuntimeError("peso não finito depois da conversão")
    d.mkdir(parents=True, exist_ok=True)
    _atomic_save(lambda p: save_file(state, str(p), metadata={"format": "pt"}), d / FILE)
    model.encoder.config.to_json_file(str(d / "config.json"), use_diff=False)
    out = {"dtype": dtype, "bytes": (d / FILE).stat().st_size, "sha256": sha256_file(d / FILE)}
    rec = {**info, **out, "arquitetura": "encoder + dropout + linear(2) sobre a média da última camada (tokens não-pad)", "classes": ["true", "fake"]}
    _atomic_save(lambda p: p.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8"), d / "detector.json")
    return out


def _state(d: Path):
    import torch
    from safetensors.torch import load_file

    return {k: v.to(torch.float32) if v.is_floating_point() else v for k, v in load_file(str(d / FILE)).items()}


def reload_check(model, d: Path, ids, idx: np.ndarray, pad: int, device, cfg: dict) -> dict[str, Any]:
    """Relê o arquivo no próprio modelo e compara os escores. Muda ``model``: só depois de gravar todo o resto."""
    a, _, _ = predict(model, ids, idx, pad, device, cfg)
    model.load_state_dict(_state(d))
    b, _, _ = predict(model, ids, idx, pad, device, cfg)
    return {"itens": len(idx), "max_abs_diff": float(np.abs(a - b).max()), "trocas": int(((a >= 0.5) != (b >= 0.5)).sum())}


def load_detector(d: str | Path, device: str = "cpu", tokenizer=None, check: bool = True):
    """(modelo em avaliação, tokenizer, ``detector.json``)."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    d = Path(d)
    info = json.loads((d / "detector.json").read_text(encoding="utf-8"))
    if check and sha256_file(d / FILE) != info["sha256"]:
        raise RuntimeError(f"{d}: pesos corrompidos (SHA-256 diferente do registrado)")
    model = build_detector(AutoModel.from_config(AutoConfig.from_pretrained(str(d))), 0.0)
    model.load_state_dict(_state(d))
    tok = tokenizer or AutoTokenizer.from_pretrained(info["encoder"]["hf_id"], revision=info["encoder"]["revision"])
    return model.to(device).eval(), tok, info


def score(model, tok, info: dict[str, Any], texts: list[str], device: str = "cpu") -> np.ndarray:
    """P(falsa). Para reproduzir um experimento, passe os textos da condição usada (``detector.json`` → ``cond``)."""
    ids = tok(list(texts), truncation=True, max_length=int(info["max_length"]))["input_ids"]
    return predict(model, ids, np.arange(len(ids)), tok.pad_token_id, device, {"eval_token_budget": 16384, "fp16": False})[0]
