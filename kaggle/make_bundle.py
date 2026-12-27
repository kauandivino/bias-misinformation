"""Gera ``dist/provbias_<adendo>_bundle.zip``: o código do commit ATUAL (``git archive``, sem dados: o
repositório não contém textos das fontes) mais ``BUNDLE_COMMIT.txt`` com o hash do commit.

Uso (na raiz do repositório, com a árvore limpa):  python kaggle/make_bundle.py [a3|a5]   (padrão: a3)
"""

import subprocess
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                  text=True, check=True).stdout.strip():
    sys.exit("árvore git suja: faça commit antes de gerar o pacote")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
name = sys.argv[1] if len(sys.argv) > 1 else "a3"
if name not in ("a3", "a5"):
    sys.exit(f"adendo desconhecido: {name}")
out = root / "dist" / f"provbias_{name}_bundle.zip"
out.parent.mkdir(exist_ok=True)
subprocess.run(["git", "archive", "--format=zip", "-o", str(out), "HEAD"], cwd=root, check=True)
with zipfile.ZipFile(out, "a") as z:
    names = z.namelist()
    if any(n.startswith("data/") for n in names):
        sys.exit("o pacote contém data/: abortado")
    z.writestr("BUNDLE_COMMIT.txt", commit + "\n")
print(out, commit)
