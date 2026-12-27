# %% [markdown]
# # Adendo A3 — ajuste fino do BERTimbau-base (Kaggle, GPU) — versão "célula por célula"
#
# Script para colar num notebook do Kaggle (uma célula por bloco `# %%`), com **GPU T4 ×2 ou P100** e
# **Internet ligada**. Passo a passo em `kaggle/README.md`.
#
# Por que esta versão: numa sessão interativa o Kaggle APAGA `/kaggle/working` quando a sessão termina.
# Por isso cada tarefa concluída é salva FORA do Kaggle assim que termina:
#   1. enviada para um repositório de dataset PRIVADO seu no Hugging Face (precisa do segredo `HF_TOKEN`
#      em Add-ons → Secrets, com permissão de escrita); e
#   2. compactada em `/kaggle/working/a3_zips/<tarefa>.zip`, com link de download na célula.
# Se a sessão cair, basta rodar de novo: as tarefas já salvas no Hugging Face são baixadas e puladas.
#
# O código do ajuste fino NÃO muda: vem do mesmo pacote `provbias_a3_bundle.zip` (commit congelado
# e6b9366) e roda o mesmo comando `a3-finetune`. Só este invólucro (salvar e retomar) é novo.
# O corpus é RECONSTRUÍDO das fontes em `/tmp`; nenhum texto das fontes vai para as saídas (ADR 0007).

# %%
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
ROOT = Path("/tmp/provbias")          # código + dados reconstruídos (NÃO vai para as saídas)
OUT = Path("/kaggle/working/a3")      # saídas do ajuste fino
ZIPS = Path("/kaggle/working/a3_zips")  # um .zip por tarefa concluída (download manual)
LOG = Path("/kaggle/working/a3_finetune.log")
MAX_HOURS = 11.0
HF_REPO = "provbias-a3-saidas"        # nome do repositório PRIVADO de dataset no seu Hugging Face

if ROOT.exists():
    shutil.rmtree(ROOT)
zips = list(INPUT.rglob("provbias_a3_bundle.zip"))
if zips:
    shutil.unpack_archive(zips[0], ROOT)
else:
    shutil.copytree(next(p.parent for p in INPUT.rglob("BUNDLE_COMMIT.txt")), ROOT)
os.environ["PROVBIAS_ROOT"] = str(ROOT)
os.chdir(ROOT)

OUT.mkdir(parents=True, exist_ok=True)
ZIPS.mkdir(parents=True, exist_ok=True)
bundle = {"commit": (ROOT / "BUNDLE_COMMIT.txt").read_text().strip(),
          "preregistro_A3_yaml_sha256": hashlib.sha256((ROOT / "projeto" / "preregistro_A3.yaml").read_bytes()).hexdigest()}
(OUT / "bundle.json").write_text(json.dumps(bundle, indent=2))
print("pacote:", bundle)

# %%
PINS = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1", "scipy==1.18.1", "scikit-learn==1.9.1",
        "PyYAML==6.0.4", "datasketch==2.0.0", "regex==2026.11.30", "transformers==5.24.1", "tokenizers==0.23.3",
        "huggingface_hub==2.5.0", "safetensors==0.8.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(ROOT)], check=True)
subprocess.run([sys.executable, "-c", "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"],
               check=True)

# %%
# Conexão com o Hugging Face (segredo HF_TOKEN). Sem ele, as tarefas ficam só nos .zip locais.
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:  # noqa: BLE001
    print("AVISO: segredo HF_TOKEN indisponível:", e)

api = repo_id = None
if HF_TOKEN:
    api = HfApi(token=HF_TOKEN)
    repo_id = f"{api.whoami()['name']}/{HF_REPO}"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    print("salvando cada tarefa em https://huggingface.co/datasets/" + repo_id, "(privado)")
else:
    print("AVISO: SEM salvamento externo. Baixe os .zip de /kaggle/working/a3_zips antes de fechar a sessão!")

# %%
# Retomada: traz as tarefas já concluídas (Hugging Face e/ou saída anexada como dado de entrada).
if api:
    snap = Path(snapshot_download(repo_id, repo_type="dataset", token=HF_TOKEN, local_dir="/tmp/a3_prev"))
    for prev in snap.glob("jobs/*/job.json"):
        dst = OUT / "jobs" / prev.parent.name
        if not (dst / "job.json").exists():
            shutil.copytree(prev.parent, dst, dirs_exist_ok=True)
            print("retomada (HF):", prev.parent.name)
for prev in INPUT.rglob("jobs/*/job.json"):
    dst = OUT / "jobs" / prev.parent.name
    if not (dst / "job.json").exists():
        shutil.copytree(prev.parent, dst, dirs_exist_ok=True)
        print("retomada (entrada):", prev.parent.name)
print("já concluídas:", sorted(p.parent.name for p in OUT.glob("jobs/*/job.json")))

# %%
# Reconstrução do corpus e dos splits a partir das fontes originais (~10 min).
def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "provbias", *args], check=True, cwd=ROOT)


for stage in ("acquire", "build", "audit", "splits"):
    run(stage)

# %%
# Salvamento de uma tarefa: .zip local + envio ao Hugging Face. Só é chamado depois que o job.json
# existe (ele é gravado por último, com os hashes dos demais arquivos).
from IPython.display import FileLink, display  # noqa: E402

saved = set()


def save_job(job_dir: Path) -> None:
    name = job_dir.name
    z = shutil.make_archive(str(ZIPS / name), "zip", root_dir=OUT, base_dir=f"jobs/{name}")
    if api:
        for _attempt in range(5):
            try:
                api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(job_dir),
                                  path_in_repo=f"jobs/{name}", commit_message=f"A3 {name}")
                api.upload_file(repo_id=repo_id, repo_type="dataset", path_or_fileobj=str(OUT / "bundle.json"),
                                path_in_repo="bundle.json", commit_message="bundle.json")
                break
            except Exception as e:  # noqa: BLE001
                print(f"  falha no envio de {name} ({e}); nova tentativa em 30 s")
                time.sleep(30)
        else:
            print(f"  ATENÇÃO: {name} NÃO foi enviado ao HF; baixe o .zip abaixo")
    saved.add(name)
    print("salva:", name)
    display(FileLink(os.path.relpath(z, "/kaggle/working")))


# Tarefas já presentes no HF não precisam ser reenviadas; as demais (ex.: vindas da entrada) são.
remote = set()
if api:
    remote = {f.split("/")[1] for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith("jobs/") and f.endswith("job.json")}
for jj in sorted(OUT.glob("jobs/*/job.json")):
    if jj.parent.name in remote:
        saved.add(jj.parent.name)
    else:
        save_job(jj.parent)

# %%
# Ajuste fino em SEGUNDO PLANO (o mesmo comando congelado). Esta célula acompanha o log e salva cada
# tarefa assim que termina. Se você interromper esta célula, o treino continua: rode-a de novo para
# voltar a acompanhar (ela não inicia um segundo treino se já houver um rodando).
if "proc" not in globals() or proc.poll() is not None:  # noqa: F821
    logf = open(LOG, "a")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "provbias", "a3-finetune", "--out", str(OUT),
                             "--max-hours", str(MAX_HOURS)], cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
    print("treino iniciado, pid", proc.pid)

pos = 0
while True:
    with open(LOG) as f:
        f.seek(pos)
        for line in f.read().splitlines():
            if "provbias" in line and "httpx" not in line:
                print(line, flush=True)
        pos = f.tell()
    for jj in sorted(OUT.glob("jobs/*/job.json")):
        if jj.parent.name not in saved:
            save_job(jj.parent)
    if proc.poll() is not None:
        break
    time.sleep(30)
print("a3-finetune terminou com código", proc.returncode)

# %%
# Resumo + pacote completo (opcional) para download único.
done = sorted(p.parent.name for p in OUT.glob("jobs/*/job.json"))
print(len(done), "tarefas concluídas;", len(saved), "salvas")
for p in sorted(OUT.glob("jobs/*/job.json")):
    r = json.loads(p.read_text())
    print(p.parent.name, "época", r["best_epoch"], "val macro-F1", round(r["best_val_macro_f1"], 4),
          "tentativas", len(r["attempts"]), "treino (min)", round(r["train_seconds"] / 60, 1))
if api:
    api.upload_file(repo_id=repo_id, repo_type="dataset", path_or_fileobj=str(LOG), path_in_repo="a3_finetune.log")
    print("tudo em https://huggingface.co/datasets/" + repo_id)
