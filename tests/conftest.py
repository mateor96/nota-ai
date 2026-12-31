"""Shared fixtures for the test suite.

The application stores its DB, audio files, uploads in progress, failed
uploads and rescue files under fixed paths derived from the user's home directory. Tests must redirect
all of them to a temp directory so they never touch the real archive. Because
both `app.db` and `app.main` hold module-level references to AUDIO_DIR,
monkeypatching must update both.

The redirect is autouse and is followed by a check that no app module still
holds a path into the real ~/.transcribe. Without that check, adding a new
storage path to the app and running the suite before teaching this file about
it writes test files into the owner's real data folder.
"""
from __future__ import annotations

import sys
from pathlib import Path

import keyring
import keyring.backend
import pytest

from app import db as db_module
from app import main as main_module
from app import pipeline as pipeline_module

# The app refuses requests whose Host header is not a loopback name (see
# app/security.py). TestClient's default host is "testserver", so every client
# is built against the URL the app is really served at instead of teaching
# production code about a test-only host.
BASE_URL = "http://localhost:8765"


class _MemoryKeyring(keyring.backend.KeyringBackend):
    """In-memory keyring backend so tests never touch the real OS keychain."""

    priority = 1

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, username: str, password: str) -> None:
        self._store[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        return self._store.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        if (service, username) not in self._store:
            raise keyring.errors.PasswordDeleteError("not found")
        del self._store[(service, username)]


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch: pytest.MonkeyPatch):
    """Replace the keyring backend per-test so api_key state never leaks."""
    backend = _MemoryKeyring()
    monkeypatch.setattr(keyring, "get_keyring", lambda: backend)
    monkeypatch.setattr(keyring, "set_password", backend.set_password)
    monkeypatch.setattr(keyring, "get_password", backend.get_password)
    monkeypatch.setattr(keyring, "delete_password", backend.delete_password)
    yield


def real_storage_paths() -> list[str]:
    """Module-level paths in the app that point into the real ~/.transcribe."""
    real_root = Path.home() / ".transcribe"
    found = []
    for mod_name, module in list(sys.modules.items()):
        if mod_name != "app" and not mod_name.startswith("app."):
            continue
        for name, value in list(vars(module).items()):
            if isinstance(value, Path) and (value == real_root or real_root in value.parents):
                found.append(f"{mod_name}.{name}")
    return sorted(found)


@pytest.fixture(autouse=True)
def _isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect DB_PATH, AUDIO_DIR, UPLOAD_DIR, FAILED_DIR and RESCUE_DIR to a
    tmp directory.

    Autouse: a test must not be able to reach the real archive by forgetting
    to ask for a fixture. Every module that imports AUDIO_DIR at module-load
    time holds its own reference that must be patched separately. UPLOAD_DIR,
    FAILED_DIR and RESCUE_DIR are only ever read through app.db at call time,
    so one patch each is enough. Those three are deliberately not created:
    the app has to make them when first needed.
    """
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    monkeypatch.setattr(db_module,       "DB_PATH",   tmp_path / "test.db")
    monkeypatch.setattr(db_module,       "AUDIO_DIR", audio_dir)
    monkeypatch.setattr(main_module,     "AUDIO_DIR", audio_dir)
    monkeypatch.setattr(pipeline_module, "AUDIO_DIR", audio_dir)
    monkeypatch.setattr(db_module,       "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(db_module,       "FAILED_DIR", tmp_path / "failed")
    monkeypatch.setattr(db_module,       "RESCUE_DIR", tmp_path / "rescue")
    leaks = real_storage_paths()
    if leaks:
        pytest.fail(
            f"{', '.join(leaks)} still point into the real ~/.transcribe - "
            "redirect them in tests/conftest.py before running any test",
            pytrace=False,
        )
    return tmp_path


@pytest.fixture
def storage(_isolated_storage: Path) -> Path:
    """The tmp directory all storage paths were redirected to."""
    return _isolated_storage


@pytest.fixture
async def initialized_db(storage: Path) -> Path:
    """Storage with init_db() already run — tables present, ready for inserts."""
    await db_module.init_db()
    return storage


@pytest.fixture
def client(storage: Path):
    """FastAPI TestClient with isolated storage; the app's lifespan runs init_db."""
    from fastapi.testclient import TestClient

    with TestClient(main_module.app, base_url=BASE_URL) as c:
        yield c


SAMPLE_SEGMENTS = [
    {
        "speaker": "SPEAKER_00",
        "start":   0.5,
        "end":     2.8,
        "text":    "Hello there.",
        "words":   [
            {"word": "Hello", "start": 0.5, "end": 1.0},
            {"word": "there", "start": 1.1, "end": 2.8},
        ],
    },
    {
        "speaker": "SPEAKER_01",
        "start":   3.0,
        "end":     6.4,
        "text":    "Hi, how are you?",
        "words":   [],
    },
    {
        "speaker": "SPEAKER_00",
        "start":   7.0,
        "end":     9.5,
        "text":    "Doing well.",
        "words":   [],
    },
]


@pytest.fixture
def tiny_whisper(monkeypatch):
    """A real mlx_whisper.Whisper with random weights, installed as the model
    the library's transcribe() would load. What it "transcribes" is noise;
    how the library feeds it is the real thing."""
    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder as holder
    from mlx_whisper.whisper import ModelDimensions, Whisper

    mx.random.seed(0)
    model = Whisper(ModelDimensions(
        n_mels=80, n_audio_ctx=1500, n_audio_state=8, n_audio_head=1, n_audio_layer=1,
        n_vocab=51865, n_text_ctx=448, n_text_state=8, n_text_head=1, n_text_layer=1,
    ), dtype=mx.float32)
    monkeypatch.setattr(holder, "model", model)
    monkeypatch.setattr(holder, "model_path", "tiny-untrained")
    return model
