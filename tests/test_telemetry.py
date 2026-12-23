"""pyannote.audio's usage telemetry must be off for every entry point.

pyannote decides at import time, from the environment, so this can only be
checked in a fresh interpreter: by the time a test runs, this process has
long since imported the app (and with it pyannote).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VAR = "PYANNOTE_METRICS_ENABLED"


def _run(code: str, env_value: str | None) -> str:
    env = {k: v for k, v in os.environ.items() if k != VAR}
    if env_value is not None:
        env[VAR] = env_value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


def test_importing_the_app_package_disables_telemetry_by_default():
    code = f"import os, app; print(os.environ.get({VAR!r}))"
    assert _run(code, env_value=None) == "false"


@pytest.mark.parametrize("value", ["true", "false"])
def test_an_explicit_setting_is_respected(value):
    """setdefault, not assignment: the owner can still opt in."""
    code = f"import os, app; print(os.environ.get({VAR!r}))"
    assert _run(code, env_value=value) == value


# The server and the eval CLI. Each case costs a full torch + pyannote import
# in a subprocess (~2 s), which is why the other modules are not listed too:
# app/__init__.py runs before any of them regardless.
@pytest.mark.parametrize("entry_point", ["app.main", "app.eval"])
def test_pyannote_sees_telemetry_disabled_whatever_is_imported_first(entry_point):
    """The real thing: import an entry point, then ask pyannote itself, and
    check that its tracking hooks record nothing that could be exported."""
    code = f"""
import importlib, os
importlib.import_module({entry_point!r})
from pyannote.audio.telemetry import metrics as m

exported = []
m.exporter.export = lambda data, *a, **k: exported.append(data)   # never reach the network

class Thing:
    pass

m.track_model_init(Thing())
m.track_pipeline_init(Thing())
m.reader.collect()
print(os.environ[{VAR!r}], m.is_metrics_enabled(), len(exported))
"""
    assert _run(code, env_value=None) == "false False 0"
