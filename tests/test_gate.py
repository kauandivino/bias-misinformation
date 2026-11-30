import pytest
import yaml

from provbias.experiments.gate import PreregistrationError, require_frozen_preregistration
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file


def _project(tmp_path, status="draft", corpus_hash=None, splits_hash=None):
    (tmp_path / "projeto").mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "corpus.parquet").write_bytes(b"corpus")
    (tmp_path / "data" / "processed" / "splits.parquet").write_bytes(b"splits")
    paths = Paths(tmp_path)
    pr = {"status": status, "studies": ["e1", "e2"],
          "corpus_sha256": corpus_hash or sha256_file(paths.corpus),
          "splits_sha256": splits_hash or sha256_file(paths.splits)}
    (tmp_path / "projeto" / "preregistro.yaml").write_text(yaml.safe_dump(pr), encoding="utf-8")
    return paths


def test_draft_blocks_confirmatory(tmp_path):
    paths = _project(tmp_path, status="draft")
    with pytest.raises(PreregistrationError):
        require_frozen_preregistration(paths, "e2")


def test_exploratory_always_allowed(tmp_path):
    paths = _project(tmp_path, status="draft")
    assert require_frozen_preregistration(paths, "e2", allow_exploratory=True) == "exploratory"


def test_frozen_with_matching_hashes_runs(tmp_path):
    paths = _project(tmp_path, status="frozen")
    assert require_frozen_preregistration(paths, "e1") == "confirmatory"


def test_frozen_but_data_changed_blocks(tmp_path):
    paths = _project(tmp_path, status="frozen", splits_hash="0" * 64)
    with pytest.raises(PreregistrationError):
        require_frozen_preregistration(paths, "e1")


def test_unregistered_study_blocks(tmp_path):
    paths = _project(tmp_path, status="frozen")
    with pytest.raises(PreregistrationError):
        require_frozen_preregistration(paths, "e5")
