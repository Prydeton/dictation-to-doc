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
ollama run llama3
```

## Configuration

By default, dictation files are watched/written in the repo-relative `inputs/`/`outputs/` folders. To use folders anywhere else on disk (e.g. a shared drive), copy [config.example.py](config.example.py) to `config.py` and set `INPUT_DIRECTORY`/`OUTPUT_DIRECTORY` to absolute paths. `config.py` is gitignored, so each machine can point at its own folders without touching tracked code.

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
ollama pull llama3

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
