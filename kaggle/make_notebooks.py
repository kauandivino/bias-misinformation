"""Gera os notebooks de GPU do adendo A8, um para o Kaggle e um para o Colab, a partir das MESMAS células.

Cada notebook é autossuficiente: leva embutido (zip em base64) o código do commit atual, sem dados nem textos
das fontes. Saída em ``dist/`` (fora do git), porque o notebook contém o commit congelado.

Uso (na raiz, com a árvore limpa, no commit de congelamento):  python kaggle/make_notebooks.py
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ["src", "configs", "projeto", "params.yaml", "pyproject.toml", "README.md"]
PINS = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1", "scipy==1.18.1", "scikit-learn==1.9.1", "PyYAML==6.0.4",
        "datasketch==2.0.0", "regex==2026.11.30", "transformers==5.24.1", "tokenizers==0.23.3", "huggingface_hub==2.5.0",
        "safetensors==0.8.0"]


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def bundle() -> tuple[str, str, str]:
    """(commit, zip em base64, SHA-256 do zip)."""
    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("árvore git suja: faça commit antes de gerar os notebooks")
    commit = git("rev-parse", "HEAD").decode().strip()
    buf = io.BytesIO(git("archive", "--format=zip", "HEAD", *BUNDLE))
    with zipfile.ZipFile(buf, "a") as z:
        if any(n.startswith("data/") for n in z.namelist()):
            sys.exit("o pacote contém data/: abortado")
        z.writestr("BUNDLE_COMMIT.txt", commit + "\n")
    raw = buf.getvalue()
    return commit, base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()


# ----------------------------------------------------------------------------------- células
INTRO = {
    "kaggle": """
        # A8 — detectores novos para a soma de escores (Kaggle)

        **Antes de rodar** (uma vez):
        1. *Settings → Accelerator → **GPU T4 x2***. Não use a P100: o PyTorch atual pode não suportá-la.
        2. *Settings → Internet → **On***.
        3. *Add-ons → Secrets*: marque o `HF_TOKEN` (o mesmo token de **escrita** do A5) para este notebook. Cada tarefa
           concluída vai para um dataset **privado** seu no Hugging Face.

        **Depois:** *Save Version → Save & Run All (Commit)*. Roda em segundo plano e você pode fechar o navegador.

        **Tempo estimado:** núcleo com 53 tarefas, ≈ 8 h com as duas T4 (≈ 15 h de GPU). Se a sessão cair ou o tempo
        acabar, rode de novo: o que já foi salvo é baixado e pulado.
        """,
    "colab": """
        # A8 — detectores novos para a soma de escores (Google Colab)

        **Antes de rodar:** *Ambiente de execução → Alterar o tipo → **GPU T4***.

        **Depois:** *Ambiente de execução → Executar tudo* e autorize o Google Drive. Cada tarefa concluída é copiada na
        hora para `MyDrive/provbias_a8/`.

        **Tempo estimado:** núcleo com 53 tarefas, ≈ 15 h numa T4, ou seja, **duas ou mais sessões** no plano gratuito. Se a
        sessão cair, rode tudo de novo: o que já está no Drive é pulado. Deixe a aba aberta.
        """,
}

CONFIG = """
    # ===== CONFIGURAÇÃO (é só isto que você pode mudar) =====
    NIVEL = "nucleo"         # "nucleo" (obrigatório para as decisões) | "opcional" (Albertina e BERTimbau-large; ~7 h de GPU a mais)
    DIVIDIR = False          # True = divide a matriz entre Kaggle (2/3) e Colab (1/3), para rodar os dois ao mesmo tempo
    MAX_HOURS = 10.8         # não começa tarefa que passe deste tempo, contado desde o início da sessão
    PLATAFORMA = "{platform}"
"""

UNPACK = """
    import base64, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
    from pathlib import Path

    CODIGO_SHA256 = "{sha}"
    CODIGO = "{b64}"

    INICIO = globals().get("INICIO", time.time())      # o tempo da sessão conta desde aqui
    ROOT = Path("/tmp/provbias")                       # código e corpus reconstruído (não vai para as saídas)
    OUT = Path("{out}")
    raw = base64.b64decode(CODIGO)
    assert hashlib.sha256(raw).hexdigest() == CODIGO_SHA256, "código embutido corrompido: baixe o notebook de novo"
    if not (ROOT / "BUNDLE_COMMIT.txt").exists():
        zipfile.ZipFile(io.BytesIO(raw)).extractall(ROOT)
    os.environ["PROVBIAS_ROOT"] = str(ROOT)
    os.chdir(ROOT)
    (OUT / "jobs").mkdir(parents=True, exist_ok=True)
    commit = (ROOT / "BUNDLE_COMMIT.txt").read_text().strip()
    (OUT / "bundle.json").write_text(json.dumps({{"commit": commit, "zip_sha256": CODIGO_SHA256, "plataforma": PLATAFORMA}}, indent=2))
    print("código congelado:", commit)
"""

INSTALL = """
    PINS = {pins}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(ROOT)], check=True)
    r = subprocess.run([sys.executable, "-c",
                        "import torch, transformers, numpy, pandas, sklearn; "
                        "print(torch.__version__, transformers.__version__, numpy.__version__, pandas.__version__); "
                        "print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); "
                        "assert torch.cuda.is_available(); torch.ones(2, device='cuda').sum().item()"],
                       capture_output=True, text=True)
    print(r.stdout, r.stderr[-1500:])
    assert r.returncode == 0, "sem GPU utilizável: escolha GPU T4 nas configurações e rode de novo"
    N_GPU = int(r.stdout.splitlines()[1].split()[0])
"""

STORE = {
    "kaggle": """
    # Salvamento fora do Kaggle: dataset PRIVADO no seu Hugging Face (segredo HF_TOKEN).
    from huggingface_hub import HfApi, snapshot_download

    api = repo = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
        api = HfApi(token=token)
        repo = f"{api.whoami()['name']}/provbias-a8-saidas"
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        os.environ["HF_TOKEN"] = token                 # também evita o limite de downloads anônimos dos modelos
        print("salvando em https://huggingface.co/datasets/" + repo, "(privado)")
    except Exception as e:
        api = repo = None
        print("AVISO: sem HF_TOKEN:", type(e).__name__, "- as saídas ficam só em /kaggle/working.")
        print("       Use 'Save & Run All (Commit)': numa sessão interativa elas se perdem quando a sessão fecha.")

    def persist(path, dest):
        if api is None:
            return
        for i in range(6):
            try:
                if path.is_dir():
                    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(path), path_in_repo=dest, commit_message=dest)
                else:
                    api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=str(path), path_in_repo=dest, commit_message=dest)
                return
            except Exception as e:
                print(f"  envio de {dest} falhou ({type(e).__name__}); nova tentativa em {30 * (i + 1)} s", flush=True)
                time.sleep(30 * (i + 1))
        print("  ATENÇÃO: não foi enviado:", dest, "(continua em", path, ")", flush=True)

    saved = set()
    if api:                                            # retomada: traz o que já foi salvo
        prev = Path(snapshot_download(repo, repo_type="dataset", token=token, local_dir="/tmp/a8_prev"))
        saved = {p.parent.name for p in prev.glob("jobs/*/job.json")}
        for n in saved:
            if not (OUT / "jobs" / n / "job.json").exists():
                shutil.copytree(prev / "jobs" / n, OUT / "jobs" / n, dirs_exist_ok=True)
    for p in Path("/kaggle/input").rglob("jobs/*/job.json"):   # ou a saída de uma versão anterior, anexada como entrada
        if not (OUT / "jobs" / p.parent.name / "job.json").exists():
            shutil.copytree(p.parent, OUT / "jobs" / p.parent.name, dirs_exist_ok=True)
    persist(OUT / "bundle.json", "bundle.json")
    print("já concluídas:", len(list(OUT.glob("jobs/*/job.json"))))
    """,
    "colab": """
    # Salvamento no Google Drive.
    from google.colab import drive

    drive.mount("/content/drive")
    SAVE = Path("/content/drive/MyDrive/provbias_a8")
    (SAVE / "jobs").mkdir(parents=True, exist_ok=True)
    try:                                               # opcional: evita o limite de downloads anônimos dos modelos
        from google.colab import userdata
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        print("sem HF_TOKEN nos segredos do Colab (não é obrigatório)")

    def persist(path, dest):
        if path.is_dir():                              # job.json por último: ele marca a tarefa como completa
            (SAVE / dest).mkdir(parents=True, exist_ok=True)
            for f in sorted(path.iterdir(), key=lambda f: f.name == "job.json"):
                shutil.copyfile(f, SAVE / dest / f.name)
        else:
            shutil.copyfile(path, SAVE / dest)

    saved = {p.parent.name for p in SAVE.glob("jobs/*/job.json")}
    for n in saved:                                    # retomada
        if not (OUT / "jobs" / n / "job.json").exists():
            shutil.copytree(SAVE / "jobs" / n, OUT / "jobs" / n, dirs_exist_ok=True)
    persist(OUT / "bundle.json", "bundle.json")
    print("já concluídas:", len(saved))
    """,
}

CORPUS = """
    # Reconstrói o corpus a partir das fontes originais (~10-20 min) e confere com o congelado.
    # Se a conferência falhar, NÃO force: copie a mensagem e me mande.
    def run(*args, **kw):
        print(">>", *args, flush=True)
        subprocess.run([sys.executable, *args], check=True, cwd=ROOT, **kw)

    if not (ROOT / "data/processed/splits.parquet").exists():
        for stage in ("acquire", "build", "audit", "splits"):
            run("-m", "provbias", stage)
    run("-c", "from provbias.paths import Paths; from provbias.config import load_params; "
              "from provbias.a8.common import require_frozen_a8 as g; P = Paths.discover(); print('portão:', g(P, load_params(P), 'a8-gpu'))")
"""

QUICK = """
    # Teste rápido do ambiente (~5 min): uma tarefa com 24 textos, fora das saídas. Pega erro de GPU antes da rodada longa.
    if not (OUT / "jobs").exists() or not list(OUT.glob("jobs/*/job.json")):
        shutil.rmtree("/tmp/a8_teste", ignore_errors=True)
        run("-m", "provbias", "a8-gpu", "--exploratory", "--limit", "24", "--out", "/tmp/a8_teste", "--only", "crawlpt_base_poe_llm4br300_r1")
        assert Path("/tmp/a8_teste/jobs/crawlpt_base_poe_llm4br300_r1/job.json").exists()
        print("ambiente OK")
    else:
        print("retomada: teste dispensado")
"""

TRAIN = """
    # Treino: um processo por GPU, em segundo plano. Esta célula acompanha e salva cada tarefa assim que termina.
    # Se você interromper a célula, o treino continua: rode-a de novo para voltar a acompanhar.
    ids = json.loads(subprocess.run([sys.executable, "-c",
        "import json; from provbias.paths import Paths; from provbias.config import load_params; from provbias.a8.common import jobs; "
        f"print(json.dumps([j.id for j in jobs(load_params(Paths.discover())['a8'], '{NIVEL}')]))"],
        capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip().splitlines()[-1])
    MINHAS = [j for i, j in enumerate(ids) if not DIVIDIR or (i % 3 == 2) == (PLATAFORMA == "colab")]
    LOGS = Path("/tmp/a8_logs"); LOGS.mkdir(exist_ok=True)

    def done():
        return {p.parent.name for p in OUT.glob("jobs/*/job.json")}

    print(len(MINHAS), "tarefas nesta plataforma;", len(done() & set(MINHAS)), "já concluídas")
    pos = globals().get("pos", {})

    def start():
        # um processo por GPU, com o tempo que resta da sessão
        for c in (OUT / "claims").glob("*"):           # libera reservas de processos que caíram
            if c.name not in done():
                shutil.rmtree(c)
        left, ps = MAX_HOURS - (time.time() - INICIO) / 3600, []
        for i in range(N_GPU):
            if i:
                time.sleep(60)
            log = LOGS / f"gpu{i}.log"
            ps.append(subprocess.Popen(
                [sys.executable, "-u", "-m", "provbias", "a8-gpu", "--out", str(OUT), "--tier", NIVEL, "--max-hours", f"{left:.2f}",
                 "--worker", f"gpu{i}", "--only", *MINHAS],
                cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}, stdout=open(log, "a"), stderr=subprocess.STDOUT))
            pos.setdefault(log, 0)
        return ps

    if "procs" not in globals() or all(p.poll() is not None for p in procs):
        procs = start()

    def follow():
        for log in pos:
            with open(log, errors="replace") as f:
                f.seek(pos[log])
                for line in f.read().splitlines():
                    if ("provbias" in line and "httpx" not in line) or "Error" in line:
                        print(f"[{log.stem}]", line[:220], flush=True)
                pos[log] = f.tell()
        for n in sorted(done() - saved):
            persist(OUT / "jobs" / n, f"jobs/{n}")
            saved.add(n)
            print(f"   salva: {n}  ({len(done() & set(MINHAS))}/{len(MINHAS)})", flush=True)

    for rodada in (1, 2):                              # tarefa que falhou por erro técnico é repetida uma vez, com a mesma semente
        while any(p.poll() is None for p in procs):
            follow()
            time.sleep(30)
        follow()
        codes = [p.returncode for p in procs]
        print("processos terminaram com códigos", codes, "(0 = ok, 2 = alguma tarefa falhou)")
        if rodada == 1 and any(codes) and set(MINHAS) - done():
            print("repetindo o que falhou")
            procs = start()
        else:
            break
"""

SUMMARY = """
    # Resumo. Se faltar tarefa, rode o notebook de novo: só o que falta será executado.
    for n in sorted(done()):
        r = json.loads((OUT / "jobs" / n / "job.json").read_text())
        print(f"{n:45s} {r['seconds'] / 60:6.1f} min", "" if r["job"]["kind"] == "emb" else
              f"época {r['best_epoch']}  val macro-F1 {r['best_val_macro_f1']:.3f}" + ("  DEGENERADO" if r["degenerate"] else ""))
    falta = [j for j in MINHAS if j not in done()]
    print("\\nFALTAM", len(falta), falta if falta else "- tudo pronto!")
    for f in [*LOGS.glob("*.log"), *OUT.glob("_run_*.json")]:
        persist(f, f"{PLATAFORMA}_{f.name}")
"""

FINAL = {
    "kaggle": """
        ## Trazer os resultados

        Quando aparecer **"tudo pronto!"**, baixe o dataset privado `provbias-a8-saidas` do seu Hugging Face (≈ 1 GB) ou, na aba
        **Output** desta versão, a pasta `a8`. Coloque o conteúdo em `data/external/a8_gpu/` no repositório, de modo que existam
        `data/external/a8_gpu/bundle.json` e `data/external/a8_gpu/jobs/`. Pode ser o zip: eu descompacto e analiso.
        """,
    "colab": """
        ## Trazer os resultados

        Quando aparecer **"tudo pronto!"**, baixe a pasta `MyDrive/provbias_a8` (≈ 1 GB; o Drive gera um zip). Coloque o conteúdo em
        `data/external/a8_gpu/` no repositório, de modo que existam `data/external/a8_gpu/bundle.json` e `data/external/a8_gpu/jobs/`.
        Pode ser o zip: eu descompacto e analiso.
        """,
}


def notebook(platform: str, sha: str, b64: str) -> dict:
    out = {"kaggle": "/kaggle/working/a8", "colab": "/content/a8"}[platform]
    d = textwrap.dedent
    cells = [("markdown", INTRO[platform]), ("code", d(CONFIG).format(platform=platform)), ("code", d(UNPACK).format(sha=sha, b64=b64, out=out)),
             ("code", d(INSTALL).format(pins=json.dumps(PINS))), ("code", STORE[platform]), ("code", CORPUS), ("code", QUICK), ("code", TRAIN),
             ("code", SUMMARY), ("markdown", FINAL[platform])]
    body = []
    for i, (kind, src) in enumerate(cells):
        src = d(src).strip("\n")
        if kind == "code":
            ast.parse(src)                             # erro de sintaxe aparece aqui, não na GPU
        c = {"cell_type": kind, "id": f"a8-{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        body.append(c | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
    if platform == "colab":
        meta |= {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}
    else:
        meta |= {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": body}


def main() -> None:
    commit, b64, sha = bundle()
    (ROOT / "dist").mkdir(exist_ok=True)
    for platform in ("kaggle", "colab"):
        p = ROOT / "dist" / f"a8_{platform}.ipynb"
        p.write_text(json.dumps(notebook(platform, sha, b64), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        print(p, f"{p.stat().st_size / 1e6:.2f} MB", commit[:12])


if __name__ == "__main__":
    main()
