"""Moving documentation must preserve frozen logical source-file fingerprints."""

import hashlib
import json
from pathlib import Path

import pytest

from feature_space_pilot import io


def relocation_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "_REPOSITORY_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs/specs").mkdir(parents=True)
    (tmp_path / "docs/path_migrations.json").write_text(
        json.dumps({"path_aliases": {"old.md": "docs/specs/old.md"}})
    )
    (tmp_path / "docs/specs/old.md").write_bytes(b"Frozen source bytes.\n")


def test_relocated_source_hash_matches_original_and_does_not_recreate_old_path(
    tmp_path, monkeypatch
):
    relocation_fixture(tmp_path, monkeypatch)
    expected = hashlib.sha256(b"Frozen source bytes.\n").hexdigest()
    assert io.file_hash(Path("old.md")) == expected
    assert io.file_hash(tmp_path / "old.md") == expected
    assert io.file_hash(tmp_path / "docs/specs/old.md") == expected
    assert not (tmp_path / "old.md").exists()


def test_real_files_take_precedence_and_unknown_paths_stay_missing(
    tmp_path, monkeypatch
):
    relocation_fixture(tmp_path, monkeypatch)
    (tmp_path / "old.md").write_bytes(b"Actual local file")
    assert io.file_hash("old.md") == hashlib.sha256(b"Actual local file").hexdigest()
    with pytest.raises(FileNotFoundError):
        io.file_hash("missing.md")
    # A same-named file outside the repository must never use repository aliases.
    with pytest.raises(FileNotFoundError):
        io.file_hash(tmp_path.parent / "old.md")


def test_relocation_destination_cannot_escape_repository(tmp_path, monkeypatch):
    relocation_fixture(tmp_path, monkeypatch)
    (tmp_path / "docs/path_migrations.json").write_text(
        json.dumps({"path_aliases": {"old.md": "../outside.md"}})
    )
    with pytest.raises(ValueError, match="outside repository"):
        io.file_hash("old.md")
