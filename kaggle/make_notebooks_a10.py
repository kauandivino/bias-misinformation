"""Gera os notebooks de GPU da parte G do adendo A10 (Colab e Kaggle), autossuficientes, a partir das células do A8.

Diferenças em relação ao A8 e ao A9: três fases em ordem (principal, placebo e inversão), a regra do placebo aplicada pelo
código, e os PESOS de cada detector salvos à parte das saídas. Saída em ``dist/`` (fora do git).

Uso (na raiz, com a árvore limpa, no commit de congelamento):  python kaggle/make_notebooks_a10.py
"""

from __future__ import annotations

import ast
import json
import textwrap

import make_notebooks as A8
from make_notebooks_a9 import swap

SCHEDULE = """
        **O que roda:** 50 ajustes do BERTimbau (texto original e sem cada um dos 4 artefatos), depois os placebos que a regra do
        pré-registro pedir (0 a 40, em blocos de 10) e, por último, 5 ajustes exploratórios do RoBERTaCrawlPT.
"""

INTRO = {
    "colab": """
        # A10, parte G — que artefatos pesam no BERTimbau ajustado (Google Colab)

        **Antes de rodar:**
        1. *Ambiente de execução → Alterar o tipo → **GPU L4***. A A100 é mais rápida; a T4 também serve.
        2. **Para guardar os pesos** (≈ 14 GB): em *Secrets* (a chave, à esquerda), crie `HF_TOKEN` com um token de **escrita** do
           Hugging Face e libere o acesso deste notebook. Sem o token, os pesos vão para o Drive enquanto houver espaço livre.

        **Depois:** *Ambiente de execução → Executar tudo* e autorize o Google Drive. Cada tarefa concluída é copiada na hora
        para `MyDrive/provbias_a10/`.
""" + SCHEDULE + """
        **Tempo estimado:** ≈ 11 h numa L4 com um bloco de placebos, mais ≈ 30 min de preparação. Se a sessão cair, rode tudo de novo:
        o que já está salvo é pulado. Deixe a aba aberta.
        """,
    "kaggle": """
        # A10, parte G — que artefatos pesam no BERTimbau ajustado (Kaggle)

        **Antes de rodar** (uma vez):
        1. *Settings → Accelerator → **GPU T4 x2***. Não use a P100: o PyTorch atual pode não suportá-la.
        2. *Settings → Internet → **On***.
        3. *Add-ons → Secrets*: marque o `HF_TOKEN` (o mesmo token de **escrita** dos adendos anteriores) para este notebook. As saídas
           e os pesos vão para dois repositórios **privados** seus no Hugging Face. Sem ele, tudo fica só na aba *Output* (limite de 20 GB).

        **Depois:** *Save Version → Save & Run All (Commit)*. Roda em segundo plano e você pode fechar o navegador.
""" + SCHEDULE + """
        **Tempo estimado:** ≈ 8 h com as duas T4 e um bloco de placebos, mais ≈ 30 min de preparação. Se não couber numa sessão, rode
        de novo: o que já foi salvo é baixado e pulado.
        """,
}

CONFIG = """
    # ===== CONFIGURAÇÃO (é só isto que você pode mudar) =====
    PESOS = "fp16"              # "fp16" (≈ 0,22 GB por detector) | "fp32" (pesos exatos, ≈ 0,44 GB) | "nao"
    MAX_HOURS = {hours}         # não começa tarefa que passe deste tempo, contado desde o início da sessão
    PLATAFORMA = "{platform}"
"""

WEIGHTS = """
    # Onde ficam os PESOS: repositório PRIVADO no Hugging Face ou, no Colab sem token, o Google Drive (se houver espaço).
    # Ficam separados das saídas: a análise não precisa deles. Falha aqui nunca apaga nem atrasa as predições.
    PASTA_PESOS = OUT / "pesos"
    PESOS_DRIVE = Path("/content/drive/MyDrive/provbias_a10_pesos") if PLATAFORMA == "colab" else None
    hf = repo_pesos = None
    pesos_salvos, pesos_locais = set(), {}
    if PESOS != "nao":
        try:
            from huggingface_hub import HfApi
            hf = HfApi(token=os.environ["HF_TOKEN"])
            repo_pesos = f"{hf.whoami()['name']}/provbias-a10-pesos"
            hf.create_repo(repo_pesos, private=True, exist_ok=True)
            if not hf.repo_info(repo_pesos).private:     # os pesos vieram de textos que não podem ser redistribuídos
                raise RuntimeError("o repositório de pesos está PÚBLICO: torne-o privado e rode de novo")
            pesos_salvos = {f.split("/")[0] for f in hf.list_repo_files(repo_pesos) if f.endswith("/weights.safetensors")}
            print("pesos em https://huggingface.co/" + repo_pesos, "(privado);", len(pesos_salvos), "já salvos")
        except Exception as e:
            hf = None
            print("sem Hugging Face para os pesos:", type(e).__name__, str(e)[:150])
            print("  ->", "vão para o Google Drive" if PESOS_DRIVE else "ficam só na pasta de saídas desta sessão")
        if PESOS_DRIVE and PESOS_DRIVE.exists():
            pesos_salvos |= {p.parent.name for p in PESOS_DRIVE.glob("*/weights.safetensors")}

    def salvar_pesos(n):
        # envia, confere o tamanho no destino e só então apaga a cópia local
        d = PASTA_PESOS / n
        arq = d / "weights.safetensors"
        tam, motivo = arq.stat().st_size, "sem destino fora da sessão"
        if hf:
            for i in range(3):
                try:
                    hf.upload_folder(repo_id=repo_pesos, folder_path=str(d), path_in_repo=n, commit_message=n)
                    if hf.get_paths_info(repo_pesos, [f"{n}/weights.safetensors"])[0].size == tam:
                        pesos_salvos.add(n)
                        shutil.rmtree(d)
                        return pesos_locais.pop(n, None)
                    motivo = "tamanho diferente no Hugging Face"
                except Exception as e:
                    motivo = f"{type(e).__name__}: {str(e)[:120]}"
                    time.sleep(20 * (i + 1))
        if PESOS_DRIVE:
            try:
                if shutil.disk_usage(PESOS_DRIVE.parent).free < tam + 2e9:     # 2 GB de folga para as saídas
                    motivo = "Google Drive sem espaço"
                else:
                    (PESOS_DRIVE / n).mkdir(parents=True, exist_ok=True)
                    for f in sorted(d.iterdir(), key=lambda f: f == arq):
                        shutil.copyfile(f, PESOS_DRIVE / n / f.name)
                    if (PESOS_DRIVE / n / arq.name).stat().st_size == tam:
                        pesos_salvos.add(n)
                        shutil.rmtree(d)
                        return pesos_locais.pop(n, None)
                    motivo = "tamanho diferente no Drive"
            except Exception as e:
                motivo = f"{type(e).__name__}: {str(e)[:120]}"
        if n not in pesos_locais:
            print(f"   pesos de {n} só nesta sessão ({motivo})", flush=True)
        pesos_locais[n] = motivo
"""

CORPUS = """
    # Reconstrói o corpus antigo, as fontes novas e os textos sem cada artefato (~20-35 min) e confere com o congelado.
    # Se a conferência falhar, NÃO force: copie a mensagem e me mande.
    def run(*args, **kw):
        print(">>", *args, flush=True)
        subprocess.run([sys.executable, *args], check=True, cwd=ROOT, **kw)

    if not (ROOT / "data/processed/splits.parquet").exists():
        for stage in ("acquire", "build", "audit", "splits"):
            run("-m", "provbias", stage)
    if not (ROOT / "data/processed/a9/splits.parquet").exists():
        run("-m", "provbias", "a9-data")
    if not (ROOT / "data/processed/e3/coverage.parquet").exists():
        run("-m", "provbias", "e3-texts")
    run("-c", "from provbias.paths import Paths; from provbias.config import load_params; "
              "from provbias.e3g.common import require_frozen_e3g as g; P = Paths.discover(); print('portão:', g(P, load_params(P), 'e3g-gpu'))")
"""

QUICK = """
    # Teste rápido do ambiente (~5 min): três tarefas com poucos textos, fora das saídas, e a releitura dos pesos gravados.
    if not list(OUT.glob("jobs/*/job.json")):
        T = Path("/tmp/a10_teste")
        shutil.rmtree(T, ignore_errors=True)
        for fase, n in (("principal", "orig_RG_0"), ("placebo", "p_comp_0_LODO_llm4br300"), ("inversao", "inv_crawlpt_base_comp_r1")):
            run("-m", "provbias", "e3g-gpu", "--exploratory", "--limit", "24", "--out", str(T), "--phase", fase, "--weights", PESOS, "--only", n)
            r = json.loads((T / "jobs" / n / "job.json").read_text())
            assert PESOS == "nao" or r["weights"]["salvo"], r["weights"]
            print("  ", n, r["env"].get("gpu"), r["weights"].get("releitura", ""))
        if PESOS != "nao":
            run("-c", "from provbias.e3g.weights import load_detector, score; "
                      f"m, t, i = load_detector('{T}/pesos/orig_RG_0', 'cuda'); print('pesos relidos do disco:', score(m, t, i, ['um texto', 'outro texto'], 'cuda'))")
        shutil.rmtree(T)
        print("ambiente OK")
    else:
        print("retomada: teste dispensado")
"""

TRAIN = """
    # Treino: um processo por GPU, em segundo plano. Esta célula acompanha e salva cada tarefa assim que termina.
    # Se você interromper a célula, o treino continua: rode-a de novo para voltar a acompanhar.
    FASES = ("principal", "placebo", "inversao")
    LOGS = Path("/tmp/a10_logs"); LOGS.mkdir(exist_ok=True)
    pos = globals().get("pos", {})
    procs = globals().get("procs", [])

    def done():
        return {p.parent.name for p in OUT.glob("jobs/*/job.json")}

    def tarefas(fase):
        r = subprocess.run([sys.executable, "-m", "provbias", "e3g-jobs", "--out", str(OUT), "--phase", fase],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-1500:]
        return json.loads(r.stdout.strip().splitlines()[-1])

    def vivos():
        return any(p.poll() is None for p in procs)

    def start(fase):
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
                [sys.executable, "-u", "-m", "provbias", "e3g-gpu", "--out", str(OUT), "--phase", fase, "--weights", PESOS,
                 "--max-hours", f"{left:.2f}", "--worker", f"gpu{i}"],
                cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}, stdout=open(log, "a"), stderr=subprocess.STDOUT))
            pos.setdefault(log, 0)
        return ps

    def follow(minhas):
        for log in pos:
            with open(log, errors="replace") as f:
                f.seek(pos[log])
                for line in f.read().splitlines():
                    if ("provbias" in line and "httpx" not in line) or "Error" in line:
                        print(f"[{log.stem}]", line[:220], flush=True)
                pos[log] = f.tell()
        for n in sorted(done() - saved):               # primeiro as predições, depois os pesos
            persist(OUT / "jobs" / n, f"jobs/{n}")
            saved.add(n)
            print(f"   salva: {n}  ({len(done() & set(minhas))}/{len(minhas)})", flush=True)
        for d in sorted(PASTA_PESOS.glob("*/detector.json")):
            if d.parent.name in done() and d.parent.name not in pesos_locais:
                salvar_pesos(d.parent.name)

    PLANO = {}
    for fase in FASES:
        if fase == "placebo" and set(PLANO["principal"]) - done():
            print("A fase principal não terminou: rode o notebook de novo para continuar. Placebos e inversão ficam para depois.")
            break
        PLANO[fase] = MINHAS = tarefas(fase)
        print(f"== fase {fase}: {len(MINHAS)} tarefas, {len(done() & set(MINHAS))} já concluídas", flush=True)
        if fase == "placebo":
            persist(OUT / "plano_placebo.json", "plano_placebo.json")
        for rodada in (1, 2):                          # tarefa que falhou por erro técnico é repetida uma vez, com a mesma semente
            if not vivos():
                if not set(MINHAS) - done():
                    break
                procs = start(fase)
            while vivos():
                follow(MINHAS)
                time.sleep(30)
            follow(MINHAS)
            codes = [p.returncode for p in procs]
            print("processos terminaram com códigos", codes, "(0 = ok, 2 = alguma tarefa falhou)")
            if not any(codes):
                break
    for n in list(pesos_locais):                       # última tentativa para o que ficou só na sessão
        if (PASTA_PESOS / n).exists() and (hf or PESOS_DRIVE):
            salvar_pesos(n)
"""

SUMMARY = """
    # Resumo. Se faltar tarefa, rode o notebook de novo: só o que falta será executado.
    for n in sorted(done()):
        r = json.loads((OUT / "jobs" / n / "job.json").read_text())
        onde = "salvos" if n in pesos_salvos else "só nesta sessão" if n in pesos_locais else r["weights"].get("motivo", "?")
        print(f"{n:32s} {r['seconds'] / 60:6.1f} min  época {r['best_epoch']}  val macro-F1 {r['best_val_macro_f1']:.3f}  pesos: {onde}"
              + ("  DEGENERADO" if r["degenerate"] else ""))
    falta = [j for js in PLANO.values() for j in js if j not in done()]
    completo = not falta and set(PLANO) == set(FASES)
    print("\\nPesos salvos fora da sessão:", len(pesos_salvos), "| só nesta sessão:", len(pesos_locais))
    print("- tudo pronto!" if completo else f"FALTAM {len(falta)} tarefas das fases já planejadas: {falta}")
    for f in [*LOGS.glob("*.log"), *OUT.glob("_run_*.json")]:
        persist(f, f"{PLATAFORMA}_{f.name}")
"""

FINAL = {
    "colab": """
        ## Trazer os resultados

        Quando aparecer **"tudo pronto!"**, baixe a pasta `MyDrive/provbias_a10` (≈ 2 GB; o Drive gera um zip) e coloque o conteúdo em
        `data/external/a10_gpu/` no repositório, de modo que existam `data/external/a10_gpu/bundle.json` e `data/external/a10_gpu/jobs/`.
        Pode ser o zip: eu descompacto e analiso.

        **Os pesos não precisam ser baixados.** Ficam no Hugging Face (`provbias-a10-pesos`, privado) ou em `MyDrive/provbias_a10_pesos`.
        Para usar um detector depois: `load_detector("caminho/comp_RG_0")`, em `provbias.e3g.weights`. Mantenha-os privados.
        """,
    "kaggle": """
        ## Trazer os resultados

        Quando aparecer **"tudo pronto!"**, baixe o dataset privado `provbias-a10-saidas` do seu Hugging Face (≈ 2 GB) ou, na aba **Output**
        desta versão, a pasta `a10`. Coloque o conteúdo em `data/external/a10_gpu/` no repositório, de modo que existam
        `data/external/a10_gpu/bundle.json` e `data/external/a10_gpu/jobs/`. Pode ser o zip: eu descompacto e analiso.

        **Os pesos não precisam ser baixados.** Ficam no Hugging Face (`provbias-a10-pesos`, privado). Para usar um detector depois:
        `load_detector("caminho/comp_RG_0")`, em `provbias.e3g.weights`. Mantenha-os privados.
        """,
}

STORE = {k: swap(v, ("a8", "a10")) for k, v in A8.STORE.items()}


def notebook(platform: str, sha: str, b64: str) -> dict:
    out, hours = {"kaggle": ("/kaggle/working/a10", 10.8), "colab": ("/content/a10", 20.0)}[platform]
    d = textwrap.dedent
    cells = [("markdown", INTRO[platform]), ("code", d(CONFIG).format(platform=platform, hours=hours)),
             ("code", d(A8.UNPACK).format(sha=sha, b64=b64, out=out)), ("code", d(A8.INSTALL).format(pins=json.dumps(A8.PINS))), ("code", STORE[platform]),
             ("code", WEIGHTS), ("code", CORPUS), ("code", QUICK), ("code", TRAIN), ("code", SUMMARY), ("markdown", FINAL[platform])]
    body = []
    for i, (kind, src) in enumerate(cells):
        src = "\n".join(x.strip() for x in src.strip("\n").splitlines()) if i == 0 else d(src).strip("\n")
        if kind == "code":
            ast.parse(src)                             # erro de sintaxe aparece aqui, não na GPU
        if "a8" in src.replace(b64, "").replace(sha, ""):
            raise ValueError(f"célula {i}: sobrou referência ao A8")
        c = {"cell_type": kind, "id": f"a10-{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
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
        p = A8.ROOT / "dist" / f"a10_{platform}.ipynb"
        p.write_text(json.dumps(notebook(platform, sha, b64), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        print(p, f"{p.stat().st_size / 1e6:.2f} MB", commit[:12])


if __name__ == "__main__":
    main()
