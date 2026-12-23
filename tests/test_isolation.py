"""The test suite must never be able to touch the owner's real ~/.transcribe."""
from __future__ import annotations

from pathlib import Path

from app import db as db_module
from app import main as main_module
from app import pipeline as pipeline_module

from .conftest import real_storage_paths

REAL_ROOT = Path.home() / ".transcribe"


def test_storage_is_redirected_without_asking_for_a_fixture(tmp_path):
    """No fixture requested here except tmp_path, to compare against."""
    for path in (db_module.DB_PATH, db_module.AUDIO_DIR, db_module.UPLOAD_DIR, db_module.FAILED_DIR,
                 db_module.RESCUE_DIR, main_module.AUDIO_DIR, pipeline_module.AUDIO_DIR):
        assert tmp_path in path.parents
        assert REAL_ROOT not in path.parents
    assert real_storage_paths() == []


def test_guard_notices_a_storage_path_the_fixture_does_not_know(monkeypatch):
    """What happens when the app grows a new folder and conftest lags behind."""
    monkeypatch.setattr(db_module, "INBOX_DIR", REAL_ROOT / "inbox", raising=False)
    monkeypatch.setattr(pipeline_module, "RESCUE_DIR", REAL_ROOT / "rescue", raising=False)
    assert real_storage_paths() == ["app.db.INBOX_DIR", "app.pipeline.RESCUE_DIR"]


def test_failed_uploads_land_in_the_redirected_folder(tmp_path):
    src = tmp_path / "upload.mp3"
    src.write_bytes(b"x")
    kept = db_module.keep_failed_audio(src, "job-1", "memo.mp3")
    assert kept.parent == tmp_path / "failed"
