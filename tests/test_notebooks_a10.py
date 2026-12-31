"""Executa as células dos notebooks do A10 (pesos, treino e resumo) com treino, Hugging Face e Drive simulados."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import make_notebooks_a10 as NB  # noqa: E402

# imita `python -m provbias e3g-jobs|e3g-gpu`: grava job.json e pesos; cai uma vez na tarefa "b" se existir o arquivo "falha"
STUB = '''
import json, sys
from pathlib import Path
a = sys.argv[1:]
out, fase = Path(a[a.index("--out") + 1]), a[a.index("--phase") + 1]
ids = {"principal": ["a", "b", "c"], "placebo": ["p1"], "inversao": ["i1"]}[fase]
if a[0] == "e3g-jobs":
    if fase == "placebo":
        (out / "plano_placebo.json").write_text("{}")
    print("aviso qualquer"); print(json.dumps(ids)); sys.exit()
bad = 0
for n in ids:
    if (out / "jobs" / n / "job.json").exists():
        continue
    try:
        (out / "claims" / n).mkdir(parents=True)
    except FileExistsError:
        continue
    f = Path(__file__).with_name("falha")
    if n == "b" and f.exists():
        bad = 2
        if f.read_text() == "uma vez":
            f.unlink()
        continue
    w = {"salvo": a[a.index("--weights") + 1] != "nao", "motivo": "desligado"}
    if w["salvo"]:
        p = out / "pesos" / n; p.mkdir(parents=True)
        (p / "weights.safetensors").write_bytes(b"w" * 1000); (p / "detector.json").write_text("{}")
    d = out / "jobs" / n; d.mkdir(parents=True); (d / "preds.parquet").write_bytes(b"x")
    (d / "job.json").write_text(json.dumps({"seconds": 60, "best_epoch": 1, "best_val_macro_f1": 0.8, "degenerate": False, "weights": w}))
sys.exit(bad)
'''


class Hub:
    """Repositório de mentira: ``files`` guarda caminho -> tamanho."""

    def __init__(self, private=True, broken=()):
        self.private, self.broken, self.files = private, set(broken), {}

    def api(self, token=None):
        assert token
        return self

    def whoami(self):
        return {"name": "eu"}

    def create_repo(self, repo, private, exist_ok):
        assert private and exist_ok

    def repo_info(self, repo):
        return types.SimpleNamespace(private=self.private)

    def list_repo_files(self, repo):
        return list(self.files)

    def upload_folder(self, repo_id, folder_path, path_in_repo, commit_message):
        if path_in_repo in self.broken:
            raise ConnectionError("fora do ar")
        self.files |= {f"{path_in_repo}/{f.name}": f.stat().st_size for f in Path(folder_path).iterdir()}

    def get_paths_info(self, repo, names):
        return [types.SimpleNamespace(size=self.files[n]) for n in names]


@pytest.fixture
def session(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "provbias").mkdir(parents=True)
    (root / "provbias" / "__init__.py").write_text("")
    (root / "provbias" / "__main__.py").write_text(STUB, encoding="utf-8")
    drive = tmp_path / "drive"
    drive.mkdir()

    def run(platform="kaggle", hub=None, free=1e12, weights="fp16", out="out", n_gpu=2):
        monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=(hub or Hub()).api))
        monkeypatch.setenv("HF_TOKEN", "x") if hub else monkeypatch.delenv("HF_TOKEN", raising=False)
        real_sleep = __import__("time").sleep
        clock = types.SimpleNamespace(time=__import__("time").time, sleep=lambda s: real_sleep(0.05))
        disk = types.SimpleNamespace(**{k: getattr(shutil, k) for k in ("rmtree", "copyfile", "copytree")}, disk_usage=lambda p: types.SimpleNamespace(free=free))
        o, sent = tmp_path / out, []
        (o / "jobs").mkdir(parents=True, exist_ok=True)
        ns = {"json": json, "os": os, "shutil": disk, "subprocess": subprocess, "sys": sys, "time": clock, "Path": Path, "ROOT": root, "OUT": o, "PESOS": weights,
              "MAX_HOURS": 5, "PLATAFORMA": platform, "INICIO": clock.time(), "N_GPU": n_gpu, "saved": set(), "persist": lambda p, d: sent.append(d)}
        for cell in (NB.WEIGHTS, NB.TRAIN, NB.SUMMARY):
            src = textwrap.dedent(cell).replace("/content/drive/MyDrive", drive.as_posix()).replace("/tmp/a10_logs", (tmp_path / "logs").as_posix())
            exec(compile(src, "celula", "exec"), ns)
        return ns, sent, o

    return types.SimpleNamespace(run=run, root=root, drive=drive)


def test_weights_go_to_the_private_hub_and_leave_the_disk(session, capsys):
    hub = Hub()
    ns, sent, out = session.run(hub=hub)
    assert ns["completo"] and ns["pesos_salvos"] == {"a", "b", "c", "p1", "i1"} and not ns["pesos_locais"]
    assert {f"{n}/weights.safetensors" for n in ns["pesos_salvos"]} <= set(hub.files) and not list((out / "pesos").glob("*"))
    assert {"jobs/a", "jobs/p1", "jobs/i1", "plano_placebo.json"} <= set(sent) and "tudo pronto" in capsys.readouterr().out


def test_upload_failure_keeps_the_local_copy_and_the_run_goes_on(session, capsys):
    ns, sent, out = session.run(hub=Hub(broken=["a"]))
    assert ns["completo"] and set(ns["pesos_locais"]) == {"a"} and (out / "pesos" / "a" / "weights.safetensors").exists() and "jobs/a" in sent
    assert "só nesta sessão" in capsys.readouterr().out


def test_public_repository_is_refused(session):
    hub = Hub(private=False)
    ns, _, out = session.run(hub=hub)
    assert not hub.files and ns["completo"] and len(list((out / "pesos").glob("*/weights.safetensors"))) == 5


def test_colab_without_token_uses_the_drive_only_while_there_is_room(session):
    ns, _, out = session.run("colab", n_gpu=1)
    assert ns["pesos_salvos"] == {"a", "b", "c", "p1", "i1"} and len(list(session.drive.glob("provbias_a10_pesos/*/weights.safetensors"))) == 5
    ns, sent, out = session.run("colab", free=1e9, out="out2", n_gpu=1)
    assert ns["completo"] and len(ns["pesos_locais"]) == 0 or set(ns["pesos_locais"].values()) == {"Google Drive sem espaço"}
    assert (out / "pesos" / "a" / "weights.safetensors").exists() and "jobs/a" in sent


def test_failed_task_is_retried_and_an_incomplete_main_phase_blocks_the_placebo(session, capsys):
    (session.root / "provbias" / "falha").write_text("uma vez")
    assert session.run(hub=Hub())[0]["completo"]
    (session.root / "provbias" / "falha").write_text("sempre")
    ns, sent, _ = session.run(hub=Hub(), out="out3")
    assert not ns["completo"] and list(ns["PLANO"]) == ["principal"] and ns["falta"] == ["b"] and "jobs/p1" not in sent
    assert "FALTAM 1" in capsys.readouterr().out
    (session.root / "provbias" / "falha").unlink()                      # nova sessão: só o que falta
    ns, sent, _ = session.run(hub=Hub(), out="out3")
    assert ns["completo"]


def test_weights_can_be_turned_off(session):
    ns, _, out = session.run(hub=Hub(), weights="nao")
    assert ns["completo"] and not ns["pesos_salvos"] and not (out / "pesos").exists()


@pytest.mark.parametrize("platform", ["colab", "kaggle"])
def test_notebooks_are_valid_and_self_contained(platform):
    nb = NB.notebook(platform, "0" * 64, "QUJD")
    txt = "".join("".join(c["source"]) for c in nb["cells"])
    assert len(nb["cells"]) == 11 and "e3-texts" in txt and "provbias-a10-saidas" in json.dumps(NB.STORE) and "a9_" not in txt.replace("a9/", "")
