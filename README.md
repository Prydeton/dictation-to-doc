# Dictate to Doc

## Prerequisits

**Python Version:** You MUST use **Python 3.9, 3.10, or 3.11**. (Python 3.12+ will fail to build the required C++ GPU bindings). If you have multiple versions of python installed, run 
```powershell
py -3.11 -m venv venv
```
> This restriction is only relevant on **Windows**, where CUDA/cuDNN bindings are pinned to older ABI builds. On macOS there is no GPU path (see below), so Python 3.9–3.12 all work fine.

**Ollama:** Ensure [Ollama](https://ollama.com) is installed and running in the background.

**LLM Model:** Make sure your target model is pulled and ready:
```powershell
ollama pull gpt-oss:20b
```

## Configuration

By default, dictation files are watched/written in the repo-relative `inputs/`/`outputs/`/`archive/` folders. To use folders anywhere else on disk (e.g. a shared drive), copy [config.example.py](config.example.py) to `config.py` and set `INPUT_DIRECTORY`/`OUTPUT_DIRECTORY` (and optionally `ARCHIVE_DIRECTORY`) to absolute paths. `config.py` is gitignored, so each machine can point at its own folders without touching tracked code.

## How it works

DSS Player Pro saves each dictation as a pair: `A.wav` and its sidecar `A.wav.xml`. As soon as **both** files of a pair are in `inputs/` (in either order, copied or moved in), the script:

1. Transcribes `A.wav` with Whisper, primed with the terms in [vocabulary.txt](vocabulary.txt) (drug names, tests, referrers - edit freely; changes apply to the next dictation without a restart).
2. Takes the patient name from the XML `<optional_header><comment>` field, falling back to asking the local model to find it in the transcript if that field is blank.
3. Edits the transcript into a finished letter with a local Ollama model (`gpt-oss:20b` by default, downloaded automatically on first start): applies dictated typist instructions, fixes grammar and obvious mis-hearings, and lays it out in paragraphs - without adding or changing clinical content. If the model is unavailable, the raw transcript is written with basic formatting instead (see `transcript_formatter.py`).
4. Writes the letter to `outputs/<Patient_Name>_<YYYYMMDD_HHMMSS>.txt` and a review report next to it, `<Patient_Name>_<YYYYMMDD_HHMMSS>-report.txt` (see below).
5. Moves the original `A.wav` and `A.wav.xml` into `archive/`, keeping their names (adding ` (2)`, ` (3)`... if that name was archived before).
6. Fills in the empty `<transcription_completed>` timestamp in the archived XML. Only that element is touched - the rest of the file stays byte-for-byte identical, and if the element is missing or already filled in the file is left alone. Set `MARK_TRANSCRIPTION_COMPLETED = False` at the top of `dictate_to_doc.py` to never modify the XML.

Pairs already sitting in `inputs/` when the script starts are processed straight away. Nothing is ever overwritten in `outputs/` or `archive/`, and if processing fails the original files are left in `inputs/`.

### Review report

Every letter gets a `-report.txt`. Its STATUS line is either `REVIEW CAREFULLY` (with the reasons) or `No automatic concerns found`. The checks are plain text comparisons between the raw transcript and the letter - no model involved - covering:

1. Numbers, measurements and doses (number words count as digits, so "six six" -> "6/6" is fine)
2. Left / right / bilateral mentions
3. Negations (no, not, nil, without, denies...)
4. Medical terms from `vocabulary.txt` that appear in only one of the two
5. Changes the model itself said it was unsure about
6. Every wording change, and how much of the dictation was reworded
7. The raw transcript, exactly as Whisper heard it

The checks catch common editing errors; they can't confirm a letter is clinically correct, so every letter still needs reading before it's sent.

To change the model, edit `OLLAMA_MODEL_NAME` at the top of `dictate_to_doc.py`; set `EDIT_LETTER_WITH_OLLAMA = False` to skip editing.

## Install (Windows)

```powershell
# Create a fresh virtual environment
python -m venv venv

# Activate the environment
.\venv\Scripts\Activate.ps1

# Install required dependencies
pip install -r requirements.txt
```

## Install (macOS / Apple Silicon)

The `libs/` folder (bundled CUDA/cuDNN DLLs) is Windows-only and is ignored automatically by `hardware_setup.py` on macOS, which falls back to CPU inference — no extra setup needed there.

```bash
# Install Ollama (native Apple Silicon app, GPU-accelerated via Metal)
brew install ollama
ollama serve &        # or launch the Ollama.app from Applications
ollama pull gpt-oss:20b

# Create a fresh virtual environment (any Python 3.9-3.12 works)
python3 -m venv venv

# Activate the environment
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

## Run the script

```powershell
python dictate_to_doc.py
```

macOS/Linux:
```bash
python dictate_to_doc.py
```

## Run as a background service (macOS)

The script is a long-running folder watcher, so for real use it should run under `launchd` rather than in a terminal window — this gives you auto-start at login and auto-restart if it ever crashes.

A template LaunchAgent is provided at [macos/com.dictationtodoc.watcher.plist](macos/com.dictationtodoc.watcher.plist).

```bash
# Edit REPLACE_WITH_PROJECT_PATH in the plist to this repo's absolute path first
cp macos/com.dictationtodoc.watcher.plist ~/Library/LaunchAgents/

launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.dictationtodoc.watcher.plist

# Check it's running
launchctl print gui/$(id -u)/com.dictationtodoc.watcher
```

The app's own rotating log (`logs/watcher.log`, see Logging below) is the main place to check what happened; `logs/watcher.out.log`/`watcher.err.log` (from the plist's `StandardOutPath`/`StandardErrorPath`) are just a fallback for fatal startup errors that occur before logging is even configured. To stop/uninstall:

```bash
launchctl bootout gui/$(id -u)/com.dictationtodoc.watcher
rm ~/Library/LaunchAgents/com.dictationtodoc.watcher.plist
```

## Logging

All activity is logged to `logs/watcher.log` (created automatically), with a new file rotated in daily and old ones kept for `LOG_RETENTION_DAYS` (default 180) before being deleted. Timestamps are always in Melbourne time, regardless of the machine's own system timezone. Output is also echoed to the console when run interactively.

To change verbosity or retention, edit the constants directly at the top of `dictate_to_doc.py` (no environment variables needed):
- `LOG_LEVEL = "INFO"` — set to `"DEBUG"` for verbose troubleshooting output (includes the raw prompt/response sent to Ollama).
- `LOG_RETENTION_DAYS = 180` — how many daily log files to keep.

### Built-in resilience

Independent of `launchd`, the script itself is now resilient to transient failures:
- A single unreadable/corrupt dictation file is caught and logged (with a full traceback) rather than crashing the watcher thread. The source files are simply left untouched in the input folder for manual review - they're only ever removed once processing succeeds.
- Patient-name extraction via Ollama retries a few times with a short delay before falling back to `Unknown_Patient`.
- At startup, the script waits (up to 60s) for Ollama to become reachable, avoiding a race where the watcher starts before `ollama serve` is ready.
- If the underlying file-watcher thread ever dies unexpectedly, it's automatically restarted without needing the whole process (and therefore `launchd`) to intervene.
