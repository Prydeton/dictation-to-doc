#!/bin/bash
# One-off macOS setup for dictation-to-doc using uv.
# Run from anywhere:  bash /Users/work/Dictations/dictation-to-doc/setup_mac.sh
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee logs/setup.log) 2>&1

step() { echo; echo "==> $*"; }
fail() { echo; echo "SETUP FAILED: $*"; exit 1; }

step "System"
sw_vers -productVersion; uname -m

step "uv"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then brew install uv || fail "brew install uv"
  else curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv installer"; fi
fi
uv --version || fail "uv not on PATH"

step "Python 3.11 + venv (./venv, as the launchd plist expects)"
uv python install 3.11 || fail "uv python install"
uv venv --python 3.11 --allow-existing venv || fail "uv venv"

step "Dependencies"
# requirements.txt is a Windows pip freeze: its pins conflict on paper
# (faster-whisper 0.10.1 declares tokenizers<0.16 / av 10.*), so install the
# exact frozen set with --no-deps, same as the working Windows environment.
uv pip install --python venv/bin/python --no-deps -r requirements.txt || fail "uv pip install"
venv/bin/python -c "import faster_whisper, watchdog, requests, ctranslate2; print('imports OK, faster-whisper', faster_whisper.__version__)" || fail "import check"

step "Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    brew install ollama || echo "WARN: could not install Ollama"
  else
    echo "WARN: Ollama not installed and Homebrew not found - install from https://ollama.com"
  fi
fi
if command -v ollama >/dev/null 2>&1; then
  # No launchd/brew services: if the server isn't already up, run it just for this script.
  if ! curl -s http://localhost:11434 >/dev/null; then
    ollama serve >logs/ollama-setup.log 2>&1 &
    OLLAMA_PID=$!
    trap 'kill $OLLAMA_PID 2>/dev/null' EXIT
  fi
  for i in $(seq 1 20); do curl -s http://localhost:11434 >/dev/null && break; sleep 2; done
  curl -s http://localhost:11434 >/dev/null || echo "WARN: Ollama server not responding"
  ollama pull gpt-oss:20b || echo "WARN: ollama pull gpt-oss:20b failed"
  ollama list || true
fi

step "Whisper large-v3 download + smoke test on sample dictation (takes a few minutes first time)"
venv/bin/python - <<'PY' || fail "whisper smoke test"
import time
from faster_whisper import WhisperModel
t = time.time()
m = WhisperModel("large-v3", device="cpu", compute_type="float32")
print(f"model loaded in {time.time()-t:.0f}s")
t = time.time()
segs, info = m.transcribe("sample_inputs/cardiology/cardiology.wav", beam_size=5)
text = "".join(s.text for s in segs).strip()
print(f"transcribed {info.duration:.0f}s of audio in {time.time()-t:.0f}s")
print("first 200 chars:", text[:200])
PY

step "DONE - start the watcher with:  cd $(pwd) && venv/bin/python dictate_to_doc.py"
