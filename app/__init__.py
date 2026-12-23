import os

# pyannote.audio 4 ships with usage telemetry switched on: every model load and
# every diarization run reports metadata (file duration, speaker-count
# arguments, a session id) to an external OpenTelemetry endpoint. That
# contradicts this app's "nothing leaves the machine" promise, so it is turned
# off here.
#
# It has to live in the package __init__: pyannote.audio.telemetry seeds
# PYANNOTE_METRICS_ENABLED from its own config ("true") at import time unless
# the variable already exists, and this file runs before any app module - the
# server, `python -m app.eval`, the tests - can import pyannote. setdefault,
# so exporting PYANNOTE_METRICS_ENABLED=true before launch still opts back in.
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
