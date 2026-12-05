# Local machine configuration for dictate_to_doc.py
#
# Copy this file to "config.py" (same folder) and edit as needed.
# config.py is gitignored - it is the single source of truth for this machine.
# Test mode (--local / ./ctl.sh test start) uses the same models below, but
# always overrides folders to local ./inputs and ./outputs so it never touches
# live clinic files.

# --- Folders (prod) ---
INPUT_DIRECTORY = "/Volumes/Volume_1/Dictation Shared"
OUTPUT_DIRECTORY = "/Volumes/Volume_1/Transcribed Dictations"

# Subfolders inside INPUT_DIRECTORY to never scan.
EXCLUDE_DIRECTORIES = ["Finished", "Repository"]

# Safety guard: when True, INPUT_DIRECTORY is strictly read-only.
# No .wav or .wav.xml files are ever moved, renamed, deleted, or modified.
READ_ONLY_INPUTS = True

# Only used if READ_ONLY_INPUTS = False:
# ARCHIVE_DIRECTORY = "/path/to/archive"

# --- Models (shared by prod and test) ---
SPEECH_TO_TEXT_MODEL = "large-v3"
# SPEECH_TO_TEXT_MODEL = "large-v3-turbo"

EDITOR_MODEL = "gemma4:12b"
# EDITOR_MODEL = "qwen3.5:9b"
# EDITOR_MODEL = "medgemma2"
# EDITOR_MODEL = "gpt-oss:20b"

# --- Optional tuning ---
# EDIT_LETTER_WITH_OLLAMA = True
# POLL_INTERVAL_SECONDS = 15
