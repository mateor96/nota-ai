# Nota.ai

A fully local, on-device audio transcription and speaker diarization web app for Apple Silicon Macs. No cloud, no subscriptions, no audio leaving your machine.

Built on [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) for transcription and [pyannote.audio](https://github.com/pyannote/pyannote-audio) for speaker separation.

Handles any audio — meetings, phone calls, voice memos, interviews — without a bot in the call, a cloud upload, or a subscription.

![Nota.ai — a speaker-labeled, click-to-seek transcript with one-click summary and export](docs/screenshot.png)

*Transcript text blurred for privacy.*

---

## Features

- **Transcription** via Whisper Large v3 Turbo — runs on the M-series GPU through Apple MLX
- **Robust on quiet & noisy audio** — a quiet recording is brought up to a common level with one constant gain (the file's loudness is measured once; silence stays as far below speech as it was recorded). Whisper then decodes the recording in one continuous pass, and voice-activity detection (pyannote segmentation-3.0) guards that pass in three ways: the decode starts and stops at the real speech, so minutes of dead air can't seed a hallucinated "Thank you / Yeah" filler loop; a loop that still forms over silence is detected and re-decoded from the point speech actually resumes; and speech that came back without any words — Whisper occasionally skips half a minute of talk — is re-decoded on its own and filled in
- **More than one language in a recording** — Whisper decodes in one language at a time, and what is said in another comes back translated, looped or not at all. So the app first listens for where the language changes, and transcribes each part in its own: an English half-hour in a German meeting, or a few English questions in between. It takes a passage of roughly 7 seconds of speech to count; shorter ones, and single foreign words, are left to the surrounding language. A sentence made up mostly of foreign terms can be mistaken for the other language. A passage that turns out not to be speech in that language goes back to the main one. A recording in one language stays one continuous pass. Recordings under a minute are taken to be in one language
- **Repeatable** — transcribing the same file again gives the same transcript
- **Real progress** — the progress bar follows the decode through the recording
- **Glossary** — a list of your own names and terms (people, companies, products, jargon). The terms are shown to Whisper as context with every 30-second window it decodes, not just the first, which makes it much more likely to write them the way you do. For each term you can note the wrong forms it tends to come out as: when one of those turns up in a transcript, the app says so and shows where and how often — in that transcript and across the archive — and replaces it only when you confirm. Nothing is corrected automatically, and a replacement can be undone. The recogniser's context is small and shared with the running text, so only about the first 20 terms (80 prompt tokens) are sent; the glossary shows which ones
- **Speaker diarization** via pyannote community-1 — separates and labels each speaker. Where two people talk at once, a word of a running sentence can land on the listener; a sentence-level pass puts such words back with the rest of their sentence, and leaves short turns that are real — an answer, a "mhm", a "ja, okay" — with whoever said them. Nobody is dropped for saying little: a participant who speaks one sentence in half an hour stays a speaker. If the automatic count is off, give the number of speakers when you upload
- **Readable transcripts** — a long turn is shown as paragraphs, split at sentence ends and pauses; the speaker is named where the speaker changes, not on every paragraph; and a listener's short "mhm" or "ja" stands inside the paragraph it was said in, marked with who said it, instead of cutting that paragraph into three blocks. This is how transcripts are displayed and exported, not what is stored: the archive keeps the speaker turns as they were recognised, so entries made before this are shown the same way without being rewritten
- **Summaries you can check** — written by a model of your choice, in the language of the recording: key points, decisions, action items and so on, each with a quote from the transcript. The app looks every quote up in the transcript; click its time to hear it. What cannot be found is marked, not shown as a quote
  - *Local:* LM Studio, Ollama
  - *Cloud:* Anthropic, OpenAI, Gemini
- **Call recording** — a menu bar app notices when a call starts and records both sides, also with headphones; one click, and the transcript follows by itself (macOS 14.4+, see below)
- **Live recording** — record directly from any audio input. The recording is written to the browser's storage second by second, so a reload, a crash or a closed tab does not lose it: the next time the app is opened it is offered under *Unsent recording*
- **Jobs survive the page** — a transcription keeps running when the page is reloaded or closed; opening the app again shows its progress, or that it is ready. Several files can be in progress at once
- **Archive** — all past transcriptions saved locally in SQLite, accessible anytime
- **Speaker renaming** — rename Speaker 00 / Speaker 01 to real names; persists per transcript
- **Export** — download as TXT, Markdown, or PDF, laid out like the transcript on screen, with the summary at the top if there is one
- **Click-to-seek** — click any word, or the time next to a paragraph, to jump to that moment in the audio

Everything runs at `localhost:8765`. No internet required after first setup.

---

## Requirements

- Apple Silicon Mac (M1 or later) — transcription runs on the M-series GPU via Apple MLX, so this is macOS / Apple Silicon only
- macOS 13+
- Python 3.11 — pinned because `pyannote.audio` isn't compatible with 3.12+ yet; `uv` installs the right version for you, no manual setup
- [uv](https://github.com/astral-sh/uv) — `brew install uv`
- [ffmpeg](https://ffmpeg.org) — `brew install ffmpeg`
- A [Hugging Face](https://huggingface.co) account (free)

---

## Setup

**1. Clone and install**

```bash
git clone https://github.com/mateor96/nota-ai.git
cd nota-ai
uv sync
```

**2. Authenticate with Hugging Face**

```bash
uv run huggingface-cli login
```

Then visit these two pages while logged in and click **Agree** on each:

- [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

> Your token needs **"Read access to public gated repositories"** enabled under token settings.

**3. Run**

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

The first transcription will download the Whisper model (~1.5 GB) and the pyannote models (~30 MB; diarization + the segmentation model used for voice-activity detection). After that, everything runs offline.

**Local access only.** The server answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, and refuses state-changing requests that come from a page on another site. That keeps a website open in your browser from reaching your archive (DNS rebinding, cross-site requests). To open the app from another device on your network on purpose, bind to all interfaces and name the hosts you will use in `NOTA_ALLOWED_HOSTS` (comma-separated names or addresses):

```bash
NOTA_ALLOWED_HOSTS=my-mac.local,192.168.1.20 uv run uvicorn app.main:app --host 0.0.0.0 --port 8765
```

There is no login, so anyone who can reach that address can then read and change the archive.

---

## Recording calls (optional)

The Record tab records one audio source, as every web page does. For calls there is **Nota Recorder**, a small menu bar app for macOS 14.4 or later. It records your microphone and what the computer plays at the same time, with speakers or headphones, without an audio driver and without a bot in the call.

```bash
macos/build-app.sh --install      # builds and installs into ~/Applications; needs the Xcode Command Line Tools
open ~/Applications/"Nota Recorder.app"
```

Recording for the first time, macOS asks for access to the microphone and to system audio. Allow both.

1. When a call starts in Zoom, Teams, Webex, FaceTime, Slack, Discord, WhatsApp, Signal or a browser (Google Meet), Nota Recorder asks whether to record it. **Everyone in the call has to agree first**; in many countries recording without consent is a criminal offence. *Copy consent request* puts a sentence for the chat on the clipboard
2. The recording ends with the call, or with *Stop and Transcribe* in the menu bar. In a browser the end cannot always be told from a video in another tab: if the microphone is off for 45 seconds while the browser still plays audio, the recorder asks whether the call is over, and ends after five minutes without an answer
3. It is transcribed like any other file and appears in the archive. If it is clear which speaker is you, you are named *Me* (*Ich* in German)

- **Menu** — *Record Now* records at any time. *Record Without Asking* skips the question for the apps you choose, after a countdown you can cancel. *Start at Login* keeps the recorder at hand
- **What is recorded** — everything the Mac plays, so also music or notification sounds during the call. The microphone is the one the call uses; if you change headsets in the middle, the recording follows
- **Muting yourself in the call does not mute the recording.** What you say to someone in the room while muted is recorded. Use *Discard Recording…* if that must not be kept
- **How calls are noticed** — by which app is using the microphone. No audio is captured before you say so
- **Nothing gets lost** — a recording is written to `~/.transcribe/recordings/` while it runs and deleted only when Nota.ai has it. After a crash it is picked up on the next start. If Nota.ai is not running, the recorder starts it (output in `~/.transcribe/server.log`)
- **The other side is missing?** macOS records silence instead of reporting a missing permission; the recorder warns you after 20 seconds. Allow it in *System Settings → Privacy & Security → Screen & System Audio Recording*
- **Moved this folder?** Run the build script again: the app remembers where Nota.ai is. If it is on the Desktop or in Documents, macOS asks once whether the recorder may read there; it needs that to start Nota.ai

---

## Summaries (optional)

Click **✦ Summarize** on any transcript. Configure the LLM provider and the kind of summary via the **⚙** icon in the header.

- **Styles** — *Meeting*, *Call*, *Interview* and *Lecture* each have their own sections (for a meeting: key points, decisions, action items, open questions, participants). *Custom* sends your own prompt and shows the model's text as it comes
- **Language** — a summary is written in the language of the transcript. The section headings exist in English and German; for other languages they are English
- **Quotes** — the model has to back each item with a quote. The app looks the quote up in the transcript and shows the words that are really there, who said them and when; click the time to play that moment. An item whose quote is not in the transcript stays, without the quote and with a note to check it. A quote proves that something was said, not that the model understood it
- **Long recordings** — the whole transcript goes to the model in one request. Only if it does not fit the model's context window is it summarized in parts and joined; the app says so, and with a local model a larger context length in LM Studio avoids it
- **Thinking** is switched off, or set to the lowest level the model allows: it took most of the time and could use up the whole answer
- **Exports** — TXT, Markdown and PDF start with the summary. So does the JSON download (`/archive/<id>/download/json`, no button in the app); SRT is subtitles only. Summaries made with earlier versions are still shown; **↻ Regenerate** replaces them

**Local providers** — no API key, runs entirely offline:

- **LM Studio** *(default)* — install [LM Studio](https://lmstudio.ai), load a chat model, start its local server. URL: `http://localhost:1234`
- **Ollama** — install [Ollama](https://ollama.com), pull a model (e.g. `ollama pull llama3.2:3b`). URL: `http://localhost:11434`

**Cloud providers** — require an API key and one extra install:

```bash
uv add anthropic     # Claude
uv add openai        # GPT
uv add google-genai  # Gemini
```

With a key, the model list in the settings comes from the provider itself; without one, or if the provider cannot be reached, a built-in list is shown.

API keys are stored in the macOS Keychain (service: `nota.ai`). One key is kept, and it is used for whichever cloud provider is selected. Saving other settings never changes it; to delete it, use **Remove stored key** in the settings dialog. Audio and transcripts never leave your machine unless you point Nota.ai at a cloud LLM — and even then, only the transcript text is sent.

---

## Tech stack

| Layer | Choice |
|---|---|
| Transcription | `mlx-whisper` + `mlx-community/whisper-large-v3-turbo`, one continuous pass per language spoken, VAD-bounded; speech left without words is re-decoded |
| Speech detection (VAD) | `pyannote/segmentation-3.0` |
| Diarization | `pyannote/speaker-diarization-community-1` |
| Backend | FastAPI + uvicorn + SSE |
| Storage | SQLite via `aiosqlite` (`~/.transcribe/archive.db`) |
| Frontend | Vanilla HTML/JS |
| Call recorder | Swift, AppKit/SwiftUI, Core Audio process tap |
| Audio pipeline | ffmpeg (16 kHz mono WAV; for Whisper a copy with one constant gain + limiter) → VAD on the audio as recorded (decode bounds, coverage check) → changes of language → Whisper |

---

## Development

```bash
uv run pytest                         # run the test suite
uv run --with playwright pytest tests/e2e   # browser tests for the frontend (need Playwright's Chromium or Google Chrome; skipped otherwise)
macos/test.sh                         # tests of the call recorder
uv run python -m app.eval             # score archived transcripts for quality issues
uv run python -m app.eval --vad       # ...also measure VAD coverage (reads the audio)
uv run python -m app.eval --baseline quality.json   # save a baseline, then flag regressions on later runs
```

`app.eval` is a reference-free quality check: with no ground-truth transcript it
can't grade word accuracy, but it flags failure *signatures* — repetition loops,
filler-only segments, speakers with almost no talk time, words transcribed over silence — so a
pipeline change that degrades a previously-good recording is caught.

---

## Notes

- Models are cached in `~/.cache/huggingface/hub`
- Transcripts and the glossary are stored in `~/.transcribe/archive.db`, the original audio in `~/.transcribe/audio/`
- Neither folder is tracked by git
- If a transcription fails, the uploaded audio is not deleted: it is moved to `~/.transcribe/failed/` and the error message says where. Nothing in that folder is cleaned up automatically — delete what you no longer need
- While a transcription runs, its upload lives in `~/.transcribe/uploads/`. If the server is killed or crashes mid-job, the next start moves what it finds there to `~/.transcribe/failed/` as `interrupted.<job id>.<ext>`
- If a finished transcript cannot be written to the archive, it is saved to `~/.transcribe/rescue/` instead and imported into the archive the next time the app starts
- A recording made in the Record tab is kept in the browser (IndexedDB, per browser profile and per address — `localhost` and `127.0.0.1` are separate) until the server has accepted the upload; from then on the server's copy is the only one
- pyannote.audio's usage telemetry is switched off (the app sets `PYANNOTE_METRICS_ENABLED=false` unless you have set the variable yourself)
