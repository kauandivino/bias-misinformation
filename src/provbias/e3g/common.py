"""Tarefas, caminhos, artefatos congelados e portão da parte G do adendo A10.

Saídas:
    <out>/jobs/<id>/...      (GPU: predições e representações; baixadas para data/external/a10_gpu)
    <out>/pesos/<id>/...     (GPU: pesos de cada detector; a análise não precisa deles)
    results/e3/g/
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from provbias.a3.common import CONTENT_KEYS, content_sha256
from provbias.a9.common import FOLD, a9_paths
from provbias.a9.common import PROTOCOL as NEW
from provbias.e3.common import SINGLES, coverage_path, placebos, texts_path
from provbias.e3.texts import ARTIFACTS
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A10G"
PHASES = ("principal", "placebo", "inversao")          # ordem de execução
GPU_STUDIES, CPU_STUDIES = ("e3g-gpu",), ("e3g-analysis",)


@dataclass(frozen=True)
class Job:
    phase: str           # principal | placebo | inversao
    encoder: str
    protocol: str        # RG (fonte no treino) | LODO (fonte fora) | NEW (treino nas antigas, teste nas 4 novas do A9)
    fold: str
    cond: str            # condição dos textos de treino e validação
    replicate: int = 0   # 0 = semente do A3

    @property
    def id(self) -> str:
        if self.phase == "inversao":
            return f"inv_{self.encoder}_{self.cond}_r{self.replicate}"
        return f"{self.cond}_{self.protocol}_{self.fold}"


def _grid(params: dict[str, Any], phase: str, conds: list[str]) -> list[Job]:
    g, e = params["e3g"], params["e3"]
    folds = [("RG", str(f)) for f in g["rg_folds"]] + [("LODO", s) for s in e["sources"]]
    return [Job(phase, g["encoder"], p, f, c) for c in conds for p, f in folds]


def main_jobs(params: dict[str, Any]) -> list[Job]:
    """50 ajustes: original e os 4 artefatos, em RG (5) e LODO (5)."""
    return _grid(params, "principal", ["orig", *ARTIFACTS])


def placebo_jobs(params: dict[str, Any], needed: list[str]) -> list[Job]:
    return _grid(params, "placebo", [placebos(a, 1)[0] for a in needed])


def inversion_jobs(params: dict[str, Any]) -> list[Job]:
    v = params["e3g"]["inversion"]
    return [Job("inversao", v["encoder"], NEW, FOLD, c, int(v["replicate"])) for c in ["orig", *ARTIFACTS]]


def tests_for(job: Job, params: dict[str, Any]) -> list[str]:
    """Condições de teste. O treino original é aplicado a tudo; os placebos no teste só entram nas trocas (RG)."""
    if job.cond != "orig":
        return [job.cond, "orig"]
    extra = [p for a in ARTIFACTS for p in placebos(a, int(params["e3"]["texts"]["placebo_draws"]))] if job.protocol == "RG" else []
    return ["orig", *SINGLES, *extra]


def used_conditions(params: dict[str, Any]) -> list[str]:
    return tests_for(Job("principal", "", "RG", "0", "orig"), params)


# ------------------------------------------------------------------------------------ regra do placebo
def is_done(out: Path, j: Job) -> bool:
    return (out / "jobs" / j.id / "job.json").exists()


def rg_preds(out: Path, params: dict[str, Any], conds: list[str]) -> pd.DataFrame:
    """Predições dentro da fonte, uma linha por item e uma coluna por célula ``treino>teste``."""
    return protocol_preds(out, params, "RG", conds)


def protocol_preds(out: Path, params: dict[str, Any], protocol: str, conds: list[str]) -> pd.DataFrame:
    cols = []
    for c in conds:
        parts = [pd.read_parquet(out / "jobs" / j.id / "preds.parquet").set_index("rid") for j in _grid(params, "", [c]) if j.protocol == protocol]
        cols.append(pd.concat(parts).sort_index())
    P = pd.concat(cols, axis=1)
    if P.isna().any().any() or P.index.has_duplicates:
        raise RuntimeError(f"{protocol}: predições incompletas ou repetidas")
    return P.rename_axis("rid").reset_index()


def placebo_plan(paths: Paths, params: dict[str, Any], out: Path) -> dict[str, Any]:
    """§4.2 do A10: placebo só para o artefato com queda pontual ≥ 0,03 na parte G, com os 50 ajustes prontos."""
    from provbias.e3.analysis import id_drop
    from provbias.experiments.common import load_inputs

    missing = [j.id for j in main_jobs(params) if not is_done(out, j)]
    if missing:
        raise RuntimeError(f"a regra do placebo exige os 50 ajustes principais; faltam {len(missing)}: {missing[:5]}")
    items = load_inputs(paths)[0][["rid", "source", "label"]].reset_index(drop=True)
    drop = id_drop({"ft": rg_preds(out, params, ["orig", *ARTIFACTS])}, items, params["e3"]["sources"])
    need = [a for a in ARTIFACTS if drop[a] >= float(params["e3"]["bert_placebo_min"])]
    return {"queda_dentro_da_fonte": drop, "minimo": float(params["e3"]["bert_placebo_min"]), "placebos": need}


def phase_jobs(paths: Paths, params: dict[str, Any], out: Path, phase: str) -> list[Job]:
    if phase == "principal":
        return main_jobs(params)
    if phase == "inversao":
        return inversion_jobs(params)
    if phase != "placebo":
        raise ValueError(phase)
    plan = placebo_plan(paths, params, out)
    (out / "plano_placebo.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return placebo_jobs(params, plan["placebos"])


# ------------------------------------------------------------------------------------ portão
def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def results_root(paths: Paths) -> Path:
    return paths.results / "e3" / "g"


def seed_reference(paths: Paths, params: dict[str, Any]) -> dict[tuple[str, str, int], Path]:
    """Predições no texto original em 3 sementes: A3 (r0; RG fold 0 em r0–r2) e A5 (LODO em r1 e r2)."""
    a3, a5 = paths.root / params["a5"]["a3_src"] / "jobs", paths.root / params["e3g"]["a5_src"] / "jobs"
    out = {("RG", str(f), 0): a3 / f"RG_{f}_F1_r0" / "preds.parquet" for f in params["e3g"]["rg_folds"]}
    out |= {("RG", "0", r): a3 / f"RG_0_F1_r{r}" / "preds.parquet" for r in (1, 2)}
    for s in params["e3"]["sources"]:
        out |= {("LODO", s, r): (a3 / f"LODO_{s}_F1_r0" if r == 0 else a5 / f"erm_LODO_{s}_r{r}") / "preds.parquet" for r in (0, 1, 2)}
    return out


def inversion_reference(paths: Paths, params: dict[str, Any]) -> dict[int, Path]:
    v = params["e3g"]["inversion"]
    root = paths.root / params["a9"]["gpu_src"] / "jobs"
    return {int(r): root / f"{v['encoder']}_erm_new_r{r}" / "preds.parquet" for r in v["reference_replicates"]}


def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Arquivos JÁ existentes lidos pela análise (CPU), com hash congelado."""
    n = a9_paths(paths)
    files = [paths.corpus, paths.splits, n.corpus, n.splits, coverage_path(paths), *seed_reference(paths, params).values(),
             *inversion_reference(paths, params).values()]
    return {f.relative_to(paths.root).as_posix(): f for f in files}


def texts_sha256(paths: Paths, conds: list[str]) -> dict[str, str]:
    """Hash do CONTEÚDO dos textos de cada condição (e de quais itens ela tocou), em ordem de ``rid``."""
    T = pd.read_parquet(texts_path(paths), columns=["rid", *conds]).sort_values("rid", kind="mergesort")
    C = pd.read_parquet(coverage_path(paths), columns=["rid", *[f"{c}|touched" for c in conds if c != "orig"]]).set_index("rid").loc[T["rid"]]
    rids, out = T["rid"].tolist(), {}
    for c in conds:
        t = C[f"{c}|touched"].tolist() if c != "orig" else [False] * len(rids)
        h = hashlib.sha256()
        for r, x, k in zip(rids, T[c].tolist(), t, strict=True):
            h.update(f"{r}\x1f{int(k)}\x1f{x}\x1e".encode("utf-8", "surrogatepass"))
        out[c] = h.hexdigest()
    return out


def data_files(paths: Paths) -> dict[str, tuple[Path, list[str]]]:
    n = a9_paths(paths)
    return {"corpus.parquet": (paths.corpus, CONTENT_KEYS["corpus.parquet"]), "splits.parquet": (paths.splits, CONTENT_KEYS["splits.parquet"]),
            "a9/corpus.parquet": (n.corpus, CONTENT_KEYS["corpus.parquet"]), "a9/splits.parquet": (n.splits, CONTENT_KEYS["splits.parquet"])}


def _load(paths: Paths) -> dict[str, Any]:
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def require_frozen_e3g(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    """GPU: os dados reconstruídos têm o CONTEÚDO congelado. CPU: os arquivos lidos têm os hashes congelados."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    pr = _load(paths)
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Parte G do A10 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos da parte G: {pr.get('studies')}")
    if study in GPU_STUDIES:
        want = pr.get("content_sha256") or {}
        for name, (path, keys) in data_files(paths).items():
            if not path.exists():
                raise PreregistrationError(f"{name}: arquivo ausente")
            if content_sha256(path, keys) != want.get(name):
                raise PreregistrationError(f"{name}: o conteúdo reconstruído difere do congelado")
        conds, frozen = used_conditions(params), pr.get("texts_sha256") or {}
        bad = [c for c, h in texts_sha256(paths, conds).items() if frozen.get(c) != h]
        if bad or set(frozen) != set(conds):
            raise PreregistrationError(f"textos neutralizados diferem dos congelados nas condições {bad or sorted(set(frozen) ^ set(conds))}")
        return "confirmatory"
    frozen, cur = dict(pr.get("artifacts_sha256") or {}), artifacts(paths, params)
    if set(frozen) != set(cur):
        raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
    for name, path in cur.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente")
        if sha256_file(path) != frozen[name]:
            raise PreregistrationError(f"{name}: hash atual difere do congelado")
    return "confirmatory"


BUNDLE_PATHS = ("src", "params.yaml", "configs", "projeto/preregistro_A10G.md")


def check_bundle(paths: Paths, src: Path) -> str:
    """O código que rodou na GPU (``bundle.json``) não difere do congelado (V1)."""
    commit = json.loads((src / "bundle.json").read_text(encoding="utf-8"))["commit"]
    frozen = _load(paths)["frozen_commit"]
    if subprocess.run(["git", "diff", "--quiet", frozen, commit, "--", *BUNDLE_PATHS], cwd=paths.root).returncode != 0:
        raise RuntimeError(f"o código da GPU ({commit[:12]}) difere do congelado ({frozen[:12]}) ou o commit não existe aqui")
    return commit
