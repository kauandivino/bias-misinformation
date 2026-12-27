# %% [markdown]
# # Adendo A5 — mitigação do atalho de proveniência durante o treino (Kaggle, 2 GPUs)
#
# Script para colar num notebook do Kaggle (uma célula por bloco `# %%`), com **GPU T4 ×2** e
# **Internet ligada**. Passo a passo em `kaggle/README.md` (seção A5). Roda célula por célula.
#
# - Um processo de treino POR GPU (`a5-finetune --worker gpuN`), cada um reservando tarefas em
#   `/kaggle/working/a5/claims/` (uma tarefa nunca roda em dois processos).
# - Cada tarefa concluída é salva FORA do Kaggle assim que termina: enviada a um dataset PRIVADO seu no
#   Hugging Face (segredo `HF_TOKEN`, com escrita) e compactada em `/kaggle/working/a5_zips/<tarefa>.zip`.
# - Se a sessão cair, rode de novo: as tarefas já salvas são baixadas e puladas.
#
# O código vem do pacote `provbias_a5_bundle.zip` (commit congelado do A5). O corpus é RECONSTRUÍDO das
# fontes em `/tmp`; nenhum texto das fontes vai para as saídas (ADR 0007).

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
ROOT = Path("/tmp/provbias")            # código + dados reconstruídos (NÃO vai para as saídas)
OUT = Path("/kaggle/working/a5")        # saídas do A5
ZIPS = Path("/kaggle/working/a5_zips")  # um .zip por tarefa concluída (download manual)
MAX_HOURS = 11.0
HF_REPO = "provbias-a5-saidas"          # repositório PRIVADO de dataset no seu Hugging Face

if ROOT.exists():
    shutil.rmtree(ROOT)
zips = list(INPUT.rglob("provbias_a5_bundle.zip"))
if zips:
    shutil.unpack_archive(zips[0], ROOT)
else:
    shutil.copytree(next(p.parent for p in INPUT.rglob("BUNDLE_COMMIT.txt")), ROOT)
os.environ["PROVBIAS_ROOT"] = str(ROOT)
os.chdir(ROOT)

OUT.mkdir(parents=True, exist_ok=True)
ZIPS.mkdir(parents=True, exist_ok=True)
bundle = {"commit": (ROOT / "BUNDLE_COMMIT.txt").read_text().strip(),
          "preregistro_A5_yaml_sha256": hashlib.sha256((ROOT / "projeto" / "preregistro_A5.yaml").read_bytes()).hexdigest()}
(OUT / "bundle.json").write_text(json.dumps(bundle, indent=2))
print("pacote:", bundle)

# %%
PINS = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1", "scipy==1.18.1", "scikit-learn==1.9.1",
        "PyYAML==6.0.4", "datasketch==2.0.0", "regex==2026.11.30", "transformers==5.24.1", "tokenizers==0.23.3",
        "huggingface_hub==2.5.0", "safetensors==0.8.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(ROOT)], check=True)
subprocess.run([sys.executable, "-c", "import torch, transformers; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)', transformers.__version__)"],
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
    print("AVISO: SEM salvamento externo. Baixe os .zip de /kaggle/working/a5_zips antes de fechar a sessão!")

# %%
# Retomada: traz as tarefas já concluídas (Hugging Face e/ou saída anexada como dado de entrada).
if api:
    snap = Path(snapshot_download(repo_id, repo_type="dataset", token=HF_TOKEN, local_dir="/tmp/a5_prev"))
    for prev in snap.glob("jobs/*/job.json"):
        dst = OUT / "jobs" / prev.parent.name
        if not (dst / "job.json").exists():
            shutil.copytree(prev.parent, dst, dirs_exist_ok=True)
            print("retomada (HF):", prev.parent.name)
for prev in INPUT.rglob("jobs/*/job.json"):
    dst = OUT / "jobs" / prev.parent.name   # só tarefas do A5 (nomes começam pelo método)
    if prev.parent.name.split("_")[0] in ("erm", "rw", "poe", "adv", "dro") and not (dst / "job.json").exists():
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
# Salvamento de uma tarefa: .zip local + envio ao Hugging Face. Só depois que o job.json existe (ele é
# gravado por último, com os hashes dos demais arquivos).
from IPython.display import FileLink, display  # noqa: E402

saved = set()


def save_job(job_dir: Path) -> None:
    name = job_dir.name
    z = shutil.make_archive(str(ZIPS / name), "zip", root_dir=OUT, base_dir=f"jobs/{name}")
    if api:
        for _attempt in range(5):
            try:
                api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(job_dir),
                                  path_in_repo=f"jobs/{name}", commit_message=f"A5 {name}")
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


remote = set()
if api:
    remote = {f.split("/")[1] for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith("jobs/") and f.endswith("job.json")}
for jj in sorted(OUT.glob("jobs/*/job.json")):
    if jj.parent.name in remote:
        saved.add(jj.parent.name)
    else:
        save_job(jj.parent)

# %%
# Treino em SEGUNDO PLANO: um processo por GPU (o 2º começa 90 s depois, para não baixar o modelo em
# paralelo). Esta célula acompanha os logs e salva cada tarefa assim que termina. Se você interromper
# esta célula, o treino continua: rode-a de novo para voltar a acompanhar (não inicia processos novos
# enquanto houver algum rodando).
import torch  # noqa: E402

n_gpu = max(1, torch.cuda.device_count())
if "procs" not in globals() or all(p.poll() is not None for p in procs):  # noqa: F821
    # reservas de tarefas não concluídas (processo que caiu) são liberadas antes de recomeçar
    claims = sorted((OUT / "claims").glob("*")) if (OUT / "claims").exists() else []
    for c in claims:
        if not (OUT / "jobs" / c.name / "job.json").exists():
            shutil.rmtree(c)
    procs, logs = [], []
    for i in range(n_gpu):
        if i:
            time.sleep(90)
        log = Path(f"/kaggle/working/a5_gpu{i}.log")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}
        procs.append(subprocess.Popen([sys.executable, "-u", "-m", "provbias", "a5-finetune", "--out", str(OUT),
                                       "--max-hours", str(MAX_HOURS), "--worker", f"gpu{i}"],
                                      cwd=ROOT, env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT))
        logs.append(log)
        print(f"processo gpu{i} iniciado, pid", procs[-1].pid)

positions = {str(lg): 0 for lg in logs}
while True:
    for lg in logs:
        with open(lg) as f:
            f.seek(positions[str(lg)])
            for line in f.read().splitlines():
                if "provbias" in line and "httpx" not in line:
                    print(f"[{lg.stem[3:]}]", line, flush=True)
            positions[str(lg)] = f.tell()
    for jj in sorted(OUT.glob("jobs/*/job.json")):
        if jj.parent.name not in saved:
            save_job(jj.parent)
    if all(p.poll() is not None for p in procs):
        break
    time.sleep(30)
print("a5-finetune terminou com códigos", [p.returncode for p in procs])

# %%
# Resumo + logs.
done = sorted(p.parent.name for p in OUT.glob("jobs/*/job.json"))
print(len(done), "tarefas concluídas (a matriz tem 52);", len(saved), "salvas")
for p in sorted(OUT.glob("jobs/*/job.json")):
    r = json.loads(p.read_text())
    print(p.parent.name, r["worker"], "época", r["best_epoch"], "val macro-F1", round(r["best_val_macro_f1"], 4),
          "tentativas", len(r["attempts"]), "treino (min)", round(r["train_seconds"] / 60, 1))
if api:
    for lg in logs:
        api.upload_file(repo_id=repo_id, repo_type="dataset", path_or_fileobj=str(lg), path_in_repo=lg.name)
    for m in OUT.glob("_run_finetune_*.json"):
        api.upload_file(repo_id=repo_id, repo_type="dataset", path_or_fileobj=str(m), path_in_repo=m.name)
    print("tudo em https://huggingface.co/datasets/" + repo_id)
