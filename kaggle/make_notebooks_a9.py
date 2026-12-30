"""Gera os notebooks de GPU do adendo A9 (Colab e Kaggle), autossuficientes, a partir das células do A8.

As células comuns (código embutido, instalação, salvamento, acompanhamento) vêm de ``make_notebooks.py``; aqui ficam
só as diferenças: a matriz menor, as fontes novas e o teste rápido. Saída em ``dist/`` (fora do git).

Uso (na raiz, com a árvore limpa, no commit de congelamento):  python kaggle/make_notebooks_a9.py
"""

from __future__ import annotations

import ast
import json
import textwrap

import make_notebooks as A8

INTRO = {
    "colab": """
        # A9 — a soma de escores em fontes nunca usadas (Google Colab)

        **Antes de rodar:** *Ambiente de execução → Alterar o tipo → **GPU L4*** (a do A8). A T4 e a A100 também servem.

        **Depois:** *Ambiente de execução → Executar tudo* e autorize o Google Drive. Cada tarefa concluída é copiada na
        hora para `MyDrive/provbias_a9/`.

        **Tempo estimado:** 21 tarefas (3 embeddings e 18 treinos), ≈ 5 h de treino numa L4, mais ≈ 30 min de preparação. Se a
        sessão cair, rode tudo de novo: o que já está no Drive é pulado. Deixe a aba aberta.
        """,
    "kaggle": """
        # A9 — a soma de escores em fontes nunca usadas (Kaggle)

        **Antes de rodar** (uma vez):
        1. *Settings → Accelerator → **GPU T4 x2***. Não use a P100: o PyTorch atual pode não suportá-la.
        2. *Settings → Internet → **On***.
        3. *Add-ons → Secrets*: marque o `HF_TOKEN` (o mesmo token de **escrita** dos adendos anteriores) para este notebook. Cada
           tarefa concluída vai para um dataset **privado** seu no Hugging Face.

        **Depois:** *Save Version → Save & Run All (Commit)*. Roda em segundo plano e você pode fechar o navegador.

        **Tempo estimado:** 21 tarefas (3 embeddings e 18 treinos), divididas entre as duas T4. Deve caber numa sessão. Se não
        couber, rode de novo: o que já foi salvo é baixado e pulado.
        """,
}

CONFIG = """
    # ===== CONFIGURAÇÃO (é só isto que você pode mudar) =====
    MAX_HOURS = {hours}         # não começa tarefa que passe deste tempo, contado desde o início da sessão
    PLATAFORMA = "{platform}"
"""

CORPUS = """
    # Reconstrói o corpus antigo e as fontes novas a partir dos originais (~15-30 min) e confere com o congelado.
    # Se a conferência falhar, NÃO force: copie a mensagem e me mande.
    def run(*args, **kw):
        print(">>", *args, flush=True)
        subprocess.run([sys.executable, *args], check=True, cwd=ROOT, **kw)

    if not (ROOT / "data/processed/splits.parquet").exists():
        for stage in ("acquire", "build", "audit", "splits"):
            run("-m", "provbias", stage)
    if not (ROOT / "data/processed/a9/splits.parquet").exists():
        run("-m", "provbias", "a9-data")
    run("-c", "from provbias.paths import Paths; from provbias.config import load_params; "
              "from provbias.a9.common import require_frozen_a9 as g; P = Paths.discover(); print('portão:', g(P, load_params(P), 'a9-gpu'))")
"""

QUICK = """
    # Teste rápido do ambiente (~5 min): duas tarefas com 24 textos, fora das saídas. Pega erro de GPU antes da rodada longa.
    if not list(OUT.glob("jobs/*/job.json")):
        shutil.rmtree("/tmp/a9_teste", ignore_errors=True)
        run("-m", "provbias", "a9-gpu", "--exploratory", "--limit", "24", "--out", "/tmp/a9_teste", "--only", "emb_xlmr_base", "xlmr_base_poe_new_r1")
        assert Path("/tmp/a9_teste/jobs/xlmr_base_poe_new_r1/job.json").exists()
        print("ambiente OK")
    else:
        print("retomada: teste dispensado")
"""


def swap(text: str, *pairs: tuple[str, str]) -> str:
    """Troca exata: falha se a célula do A8 mudar e o trecho não existir mais."""
    for a, b in pairs:
        if a not in text:
            raise ValueError(f"trecho ausente na célula do A8: {a[:60]!r}")
        text = text.replace(a, b)
    return text


TRAIN = swap(A8.TRAIN, ("from provbias.a8.common import jobs", "from provbias.a9.common import jobs"),
             ("""jobs(load_params(Paths.discover())['a8'], '{NIVEL}')""", "jobs(load_params(Paths.discover())['a9'])"),
             ("""MINHAS = [j for i, j in enumerate(ids) if not DIVIDIR or (i % 3 == 2) == (PLATAFORMA == "colab")]""", "MINHAS = ids"),
             ('"a8-gpu", "--out", str(OUT), "--tier", NIVEL, "--max-hours"', '"a9-gpu", "--out", str(OUT), "--max-hours"'), ("a8_logs", "a9_logs"))
STORE = {k: swap(v, ("a8", "a9")) for k, v in A8.STORE.items()}
FINAL = {k: swap(v, ("a8", "a9"), ("≈ 1 GB", "≈ 350 MB")) for k, v in A8.FINAL.items()}


def notebook(platform: str, sha: str, b64: str) -> dict:
    out, hours = {"kaggle": ("/kaggle/working/a9", 10.8), "colab": ("/content/a9", 20.0)}[platform]
    d = textwrap.dedent
    cells = [("markdown", INTRO[platform]), ("code", d(CONFIG).format(platform=platform, hours=hours)),
             ("code", d(A8.UNPACK).format(sha=sha, b64=b64, out=out)), ("code", d(A8.INSTALL).format(pins=json.dumps(A8.PINS))), ("code", STORE[platform]),
             ("code", CORPUS), ("code", QUICK), ("code", TRAIN), ("code", A8.SUMMARY), ("markdown", FINAL[platform])]
    body = []
    for i, (kind, src) in enumerate(cells):
        src = d(src).strip("\n")
        if kind == "code":
            ast.parse(src)                             # erro de sintaxe aparece aqui, não na GPU
        if "a8" in src.replace(b64, "") or "NIVEL" in src:
            raise ValueError(f"célula {i}: sobrou referência ao A8")
        c = {"cell_type": kind, "id": f"a9-{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        body.append(c | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
    if platform == "colab":
        meta |= {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}
    else:
        meta |= {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": body}


def main() -> None:
    commit, b64, sha = A8.bundle()
    (A8.ROOT / "dist").mkdir(exist_ok=True)
    for platform in ("colab", "kaggle"):
        p = A8.ROOT / "dist" / f"a9_{platform}.ipynb"
        p.write_text(json.dumps(notebook(platform, sha, b64), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        print(p, f"{p.stat().st_size / 1e6:.2f} MB", commit[:12])


if __name__ == "__main__":
    main()
