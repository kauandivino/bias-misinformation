# %% [markdown]
# # Adendo A3 — ajuste fino do BERTimbau-base (Kaggle, GPU)
#
# Script para colar num notebook do Kaggle (uma célula por bloco `# %%`), com **GPU T4 ×2 ou P100** e
# **Internet ligada**. Passo a passo em `kaggle/README.md`.
#
# - O código vem do pacote `provbias_a3_bundle.zip` (dataset PRIVADO seu no Kaggle, só com código;
#   gerado por `kaggle/make_bundle.py` a partir do commit congelado).
# - O corpus é RECONSTRUÍDO das fontes originais pelo próprio pipeline, em `/tmp` (fora das saídas do
#   notebook), e conferido pelos hashes congelados no `preregistro_A3.yaml`. Nenhum texto das fontes é
#   gravado em `/kaggle/working` (ADR 0007).
# - As saídas (predições e representações, sem texto) vão para `/kaggle/working/a3`. A execução é
#   retomável: numa nova sessão, anexe a saída da sessão anterior como dado de entrada.

# %%
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT = Path("/kaggle/input")
ROOT = Path("/tmp/provbias")          # código + dados reconstruídos (NÃO vai para as saídas)
OUT = Path("/kaggle/working/a3")      # saídas do ajuste fino (vão para as saídas do notebook)
MAX_HOURS = 11.0                      # sessão do Kaggle: 12 h

# O Kaggle pode manter o .zip ou descompactá-lo ao criar o dataset: aceita os dois.
if ROOT.exists():
    shutil.rmtree(ROOT)
zips = list(INPUT.rglob("provbias_a3_bundle.zip"))
if zips:
    shutil.unpack_archive(zips[0], ROOT)
else:
    src_dir = next(p.parent for p in INPUT.rglob("BUNDLE_COMMIT.txt"))
    shutil.copytree(src_dir, ROOT)
os.environ["PROVBIAS_ROOT"] = str(ROOT)
os.chdir(ROOT)

# Identidade do código (commit congelado) e do adendo, gravadas nas saídas.
import hashlib  # noqa: E402
import json  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
bundle = {"commit": (ROOT / "BUNDLE_COMMIT.txt").read_text().strip(),
          "preregistro_A3_yaml_sha256": hashlib.sha256((ROOT / "projeto" / "preregistro_A3.yaml").read_bytes()).hexdigest()}
(OUT / "bundle.json").write_text(json.dumps(bundle, indent=2))
print("pacote:", bundle)

# %%
# Versões fixadas (as mesmas do ambiente local). O torch com CUDA já vem no Kaggle e é mantido.
PINS = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1", "scipy==1.18.1", "scikit-learn==1.9.1",
        "PyYAML==6.0.4", "datasketch==2.0.0", "regex==2026.11.30", "transformers==5.24.1", "tokenizers==0.23.3",
        "huggingface_hub==2.5.0", "safetensors==0.8.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(ROOT)], check=True)
subprocess.run([sys.executable, "-c", "import torch, transformers, numpy, pandas; "
                "print(torch.__version__, torch.cuda.is_available(), transformers.__version__, numpy.__version__, pandas.__version__)"],
               check=True)

# %%
# Retomada: copia as tarefas já concluídas de uma sessão anterior (saída anexada como dado de entrada).
for prev in INPUT.rglob("jobs/*/job.json"):
    src = prev.parent
    dst = OUT / "jobs" / src.name
    if not (dst / "job.json").exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print("retomada: copiada", src.name)

# %%
# Reconstrução do corpus e dos splits a partir das fontes originais (~20–30 min em CPU).
def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "provbias", *args], check=True, cwd=ROOT)


for stage in ("acquire", "build", "audit", "splits"):
    run(stage)

# %%
# Ajuste fino. O portão confere: adendo congelado; corpus e splits iguais aos congelados (hash do arquivo
# ou, se só os metadados de gravação diferirem, hash do CONTEÚDO); pesos do modelo iguais aos do A1.
run("a3-finetune", "--out", str(OUT), "--max-hours", str(MAX_HOURS))

# %%
# Resumo da sessão: tarefas concluídas e o que falta.
done = sorted(p.parent.name for p in OUT.glob("jobs/*/job.json"))
print(len(done), "tarefas concluídas:", done)
for p in sorted(OUT.glob("jobs/*/job.json")):
    r = json.loads(p.read_text())
    print(p.parent.name, "época", r["best_epoch"], "val macro-F1", round(r["best_val_macro_f1"], 4),
          "tentativas", len(r["attempts"]), "treino (min)", round(r["train_seconds"] / 60, 1))
