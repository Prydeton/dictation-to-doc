#!/bin/bash
# Simple control script for dictation-to-doc (macOS)
#
# Usage:
#   ./ctl.sh test start|stop|status|history [N]|logs [N]
#   ./ctl.sh prod start|stop|status|history [N]|logs [N]
#   ./ctl.sh status

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$PROJECT_DIR/venv/bin/python"
SCRIPT="$PROJECT_DIR/dictate_to_doc.py"
PID_DIR="$PROJECT_DIR/.pids"
TEST_PID_FILE="$PID_DIR/test.pid"
PROD_PID_FILE="$PID_DIR/prod.pid"
LOG_DIR="$PROJECT_DIR/logs"

LAUNCH_LABEL="com.dictationtodoc.watcher"
PLIST_PATH="$HOME/Library/LaunchAgents/${LAUNCH_LABEL}.plist"

usage() {
  cat <<EOF
Usage:
  ./ctl.sh test start|stop|status|history [N]|logs [N]
  ./ctl.sh prod start|stop|status|history [N]|logs [N]
  ./ctl.sh status
EOF
  exit 1
}

require_venv() {
  if [ ! -x "$PYTHON" ]; then
    echo "ERROR: Python venv not found at $PYTHON"
    echo "Run ./setup_mac.sh first."
    exit 1
  fi
}

# --- Test environment (local ./inputs and ./outputs, never touches /Volumes) ---

test_pid() {
  if [ -f "$TEST_PID_FILE" ]; then
    local pid
    pid="$(cat "$TEST_PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  return 1
}

test_start() {
  require_venv
  if pid="$(test_pid)"; then
    echo "test: already running (PID $pid)"
    return 0
  fi
  mkdir -p "$PID_DIR" "$LOG_DIR"
  PATH="/opt/homebrew/bin:/usr/local/bin:$PATH" \
    nohup "$PYTHON" "$SCRIPT" --local >>"$LOG_DIR/test.out.log" 2>>"$LOG_DIR/test.err.log" </dev/null &
  local pid=$!
  echo "$pid" >"$TEST_PID_FILE"
  sleep 1
  if kill -0 "$pid" 2>/dev/null; then
    echo "test: started (PID $pid)"
    echo "  inputs:  $PROJECT_DIR/inputs"
    echo "  outputs: $PROJECT_DIR/outputs"
    echo "  log:     $LOG_DIR/test.log"
  else
    rm -f "$TEST_PID_FILE"
    echo "test: failed to start - check $LOG_DIR/test.err.log"
    exit 1
  fi
}

test_stop() {
  if ! pid="$(test_pid)"; then
    rm -f "$TEST_PID_FILE"
    echo "test: not running"
    return 0
  fi
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$TEST_PID_FILE"
  echo "test: stopped"
}

test_status() {
  if pid="$(test_pid)"; then
    echo "test: RUNNING (PID $pid)  [inputs/ -> outputs/, log: logs/test.log]"
  else
    echo "test: STOPPED"
  fi
}

# --- Prod environment (background daemon with caffeinate, reads config.py) ---

prod_pid() {
  if [ -f "$PROD_PID_FILE" ]; then
    local pid
    pid="$(cat "$PROD_PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  return 1
}

prod_is_launchd_loaded() {
  [ "$(uname -s)" = "Darwin" ] && launchctl print "gui/$(id -u)/$LAUNCH_LABEL" >/dev/null 2>&1
}

prod_start() {
  require_venv

  if [ ! -f "$PROJECT_DIR/config.py" ]; then
    echo "ERROR: $PROJECT_DIR/config.py not found."
    echo "Copy config.example.py to config.py and verify your paths before starting prod."
    exit 1
  fi

  local input_dir
  input_dir="$("$PYTHON" -c "import sys; sys.path.insert(0, '$PROJECT_DIR'); import config; print(getattr(config, 'INPUT_DIRECTORY', ''))")"
  if [ -n "$input_dir" ] && [ ! -d "$input_dir" ]; then
    echo "ERROR: INPUT_DIRECTORY is not mounted or does not exist: $input_dir"
    exit 1
  fi

  if pid="$(prod_pid)"; then
    echo "prod: already running (PID $pid)"
    return 0
  fi

  # Ensure any old launchd instance is unloaded so we don't run twice.
  if prod_is_launchd_loaded; then
    launchctl bootout "gui/$(id -u)/$LAUNCH_LABEL" 2>/dev/null || true
    sleep 1
  fi

  mkdir -p "$PID_DIR" "$LOG_DIR"
  if [ "$(uname -s)" = "Darwin" ] && [ -x /usr/bin/caffeinate ]; then
    PATH="/opt/homebrew/bin:/usr/local/bin:$PATH" \
      nohup /usr/bin/caffeinate -i "$PYTHON" "$SCRIPT" >>"$LOG_DIR/watcher.out.log" 2>>"$LOG_DIR/watcher.err.log" </dev/null &
  else
    PATH="/opt/homebrew/bin:/usr/local/bin:$PATH" \
      nohup "$PYTHON" "$SCRIPT" >>"$LOG_DIR/watcher.out.log" 2>>"$LOG_DIR/watcher.err.log" </dev/null &
  fi
  local pid=$!
  echo "$pid" >"$PROD_PID_FILE"
  sleep 1
  if kill -0 "$pid" 2>/dev/null; then
    echo "prod: started (PID $pid)"
    echo "  log: $LOG_DIR/watcher.log"
  else
    rm -f "$PROD_PID_FILE"
    echo "prod: failed to start - check $LOG_DIR/watcher.err.log"
    exit 1
  fi
}

prod_stop() {
  local stopped=0
  if prod_is_launchd_loaded; then
    launchctl bootout "gui/$(id -u)/$LAUNCH_LABEL" 2>/dev/null || true
    stopped=1
  fi
  if pid="$(prod_pid)"; then
    # Stop both caffeinate wrapper and its child python process cleanly.
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PROD_PID_FILE"
    stopped=1
  else
    rm -f "$PROD_PID_FILE"
  fi
  if [ "$stopped" -eq 1 ]; then
    echo "prod: stopped"
  else
    echo "prod: not running"
  fi
}

prod_status() {
  if pid="$(prod_pid)"; then
    echo "prod: RUNNING (PID $pid)"
  elif prod_is_launchd_loaded; then
    echo "prod: RUNNING (via launchd: $LAUNCH_LABEL)"
  else
    echo "prod: STOPPED"
  fi
  if [ -f "$PROJECT_DIR/config.py" ] && [ -x "$PYTHON" ]; then
    "$PYTHON" - <<PY
import sys
sys.path.insert(0, "$PROJECT_DIR")
import dictate_to_doc as d
cfg = d.load_runtime_config(local_mode=False)
print(f"  input:     {cfg.input_dir} (read_only={cfg.read_only_inputs})")
print(f"  output:    {cfg.output_dir}")
print(f"  models:    STT={cfg.speech_to_text_model}, Editor={cfg.editor_model}")
PY
  fi
}

ollama_status() {
  if curl -s -m 2 http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "ollama: RUNNING (http://localhost:11434)"
  else
    echo "ollama: NOT REACHABLE"
  fi
}

show_history() {
  local db_path="$1"
  local limit="${2:-20}"
  local py="$PYTHON"
  [ -x "$py" ] || py="python3"

  if [ ! -f "$db_path" ]; then
    echo "No transcriptions recorded yet ($db_path does not exist)."
    return 0
  fi

  "$py" - "$db_path" "$limit" <<'PY'
import os, sqlite3, sys

db_path, limit = sys.argv[1], int(sys.argv[2])
conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row
has_table = conn.execute(
    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transcriptions'"
).fetchone()
if not has_table:
    print("No transcriptions table yet.")
    sys.exit(0)

rows = conn.execute(
    """
    SELECT transcribed_at, author_id, source_filename, output_filename,
           stt_seconds, editor_seconds, editor_model, review_status
    FROM transcriptions
    ORDER BY id DESC
    LIMIT ?
    """,
    (limit,),
).fetchall()

if not rows:
    print("No transcriptions recorded yet.")
    sys.exit(0)

headers = ("WHEN", "AUTHOR", "SOURCE", "OUTPUT", "STT", "LLM", "MODEL", "STATUS")
table = []
for r in rows:
    when = (r["transcribed_at"] or "")[:19].replace("T", " ")
    stt = f"{r['stt_seconds']:.0f}s" if r["stt_seconds"] is not None else "-"
    llm = f"{r['editor_seconds']:.0f}s" if r["editor_seconds"] is not None else "-"
    status = "REVIEW" if (r["review_status"] or "").startswith("REVIEW") else "OK"
    table.append((
        when,
        r["author_id"] or "?",
        r["source_filename"] or "?",
        r["output_filename"] or "?",
        stt,
        llm,
        r["editor_model"] or "-",
        status,
    ))

widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
fmt = "  ".join(f"{{:<{w}}}" for w in widths)
print(fmt.format(*headers))
print("  ".join("-" * w for w in widths))
for row in table:
    print(fmt.format(*row))
PY
}

show_logs() {
  local log_path="$1"
  local lines="${2:-}"
  if [ ! -f "$log_path" ]; then
    echo "No log file yet ($log_path)."
    return 0
  fi
  if [ -n "$lines" ]; then
    tail -n "$lines" "$log_path"
  else
    tail -n 40 -f "$log_path"
  fi
}

# --- Dispatch ---

# Guard: if 'prod' is invoked from the dev folder while a sibling
# dictation-to-doc-prod folder exists, forward to prod so we never accidentally
# start a second prod instance with a separate state.db.
if [ "${1:-}" = "prod" ] && [ "$(basename "$PROJECT_DIR")" != "dictation-to-doc-prod" ]; then
  SIBLING_PROD="$(dirname "$PROJECT_DIR")/dictation-to-doc-prod"
  if [ -x "$SIBLING_PROD/ctl.sh" ]; then
    echo "(forwarding to $SIBLING_PROD)"
    exec "$SIBLING_PROD/ctl.sh" "$@"
  fi
fi

case "${1:-}" in
  test)
    case "${2:-}" in
      start)   test_start ;;
      stop)    test_stop ;;
      status)  test_status ;;
      history) show_history "$PROJECT_DIR/state-test.db" "${3:-20}" ;;
      logs)    show_logs "$LOG_DIR/test.log" "${3:-}" ;;
      *)       usage ;;
    esac
    ;;
  prod)
    case "${2:-}" in
      start)   prod_start ;;
      stop)    prod_stop ;;
      status)  prod_status ;;
      history) show_history "$PROJECT_DIR/state.db" "${3:-20}" ;;
      logs)    show_logs "$LOG_DIR/watcher.log" "${3:-}" ;;
      *)       usage ;;
    esac
    ;;
  status)
    test_status
    prod_status
    ollama_status
    ;;
  *)
    usage
    ;;
esac
