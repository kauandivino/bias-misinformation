"""Estágio ``acquire``: baixa as fontes fixadas em configs/sources.yaml e verifica a integridade.

Política de integridade (trust-on-first-use + lock versionado):
  1. Na primeira aquisição de um arquivo, o hash observado é gravado em configs/sources.lock.json.
  2. Nas seguintes, o conteúdo precisa bater com o lock; divergência = erro (nunca sobrescrita
     silenciosa). Para atualizar conscientemente: ``provbias acquire --refresh-lock <fonte>``.
  3. Zips são extraídos com proteção contra "zip slip" e verificados pelo hash de conteúdo
     dos membros (independe de metadados do contêiner).
Os arquivos baixados são tratados como DADOS: nada do que vem das fontes é executado.
"""

from __future__ import annotations

import shutil
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from provbias.paths import Paths
from provbias.utils.hashing import content_hash, sha256_file
from provbias.utils.io import read_json, write_json
from provbias.utils.logging import get_logger

log = get_logger(__name__)

USER_AGENT = "provbias-research-pipeline/0.1 (academic research; data acquisition)"


class IntegrityError(RuntimeError):
    """Conteúdo baixado diverge do hash registrado no lock."""


def _download(url: str, dest: Path, retries: int = 3, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001 - registramos e tentamos de novo
            last = e
            log.warning("Falha ao baixar %s (tentativa %d/%d): %s", url, attempt, retries, e)
            time.sleep(2 ** attempt)
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"Não foi possível baixar {url}: {last}")


def _safe_extract(zip_path: Path, target: Path) -> list[tuple[str, str]]:
    """Extrai apenas arquivos regulares com caminhos relativos seguros; devolve (caminho, sha256)."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    members: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts or ":" in info.filename:
                raise IntegrityError(f"Caminho inseguro no zip {zip_path.name}: {info.filename!r}")
            out = target.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            members.append((rel.as_posix(), sha256_file(out)))
    return members


def extracted_dir(paths: Paths, file_cfg: dict[str, Any]) -> Path:
    dest = paths.raw / file_cfg["dest"]
    return dest.parent / "extracted" / dest.stem


def _verify_or_record(key: str, observed: str, lock: dict[str, Any], refresh: bool) -> str:
    expected = lock.get(key, {}).get("sha256")
    if expected is None:
        return "recorded"
    if expected == observed:
        return "verified"
    if refresh:
        return "refreshed"
    raise IntegrityError(
        f"{key}: hash observado {observed[:12]}… difere do lock {expected[:12]}…. "
        "A fonte mudou? Investigue antes de usar --refresh-lock."
    )


def acquire(paths: Paths, sources: dict[str, Any], only: list[str] | None = None,
            refresh_lock: list[str] | None = None) -> dict[str, Any]:
    lock: dict[str, Any] = read_json(paths.sources_lock) if paths.sources_lock.exists() else {}
    refresh = set(refresh_lock or [])
    report: dict[str, Any] = {}
    for src_id, src in sources.items():
        if only and src_id not in only:
            continue
        for f in src["files"]:
            key = f"{src_id}/{f['name']}"
            dest = paths.raw / f["dest"]
            kind = f.get("kind", "file")
            if kind == "file":
                if not dest.exists() or (lock.get(key) and sha256_file(dest) != lock[key]["sha256"]):
                    log.info("Baixando %s", key)
                    _download(f["url"], dest)
                observed = sha256_file(dest)
                status = _verify_or_record(key, observed, lock, src_id in refresh)
                entry = {"sha256": observed, "kind": kind, "url": f["url"], "bytes": dest.stat().st_size}
            elif kind == "zip":
                exdir = extracted_dir(paths, f)
                if not dest.exists():
                    log.info("Baixando %s", key)
                    _download(f["url"], dest)
                log.info("Extraindo e verificando %s", key)
                members = _safe_extract(dest, exdir)
                observed = content_hash(members)
                status = _verify_or_record(key, observed, lock, src_id in refresh)
                entry = {"sha256": observed, "kind": kind, "url": f["url"], "n_members": len(members),
                         "hash_scope": "content of extracted members"}
            else:
                raise ValueError(f"kind desconhecido para {key}: {kind}")
            if status in {"recorded", "refreshed"}:
                entry["locked_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
                lock[key] = entry
            else:
                entry["locked_utc"] = lock[key].get("locked_utc")
            log.info("%-40s %s (%s…)", key, status, observed[:12])
            report[key] = {"status": status, **entry}
    write_json(dict(sorted(lock.items())), paths.sources_lock)
    return report
