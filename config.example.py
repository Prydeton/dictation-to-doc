# Local machine configuration for dictate_to_doc.py
#
# Copy this file to "config.py" (same folder) and edit the paths below.
# config.py is gitignored - it's never committed, so each machine (your
# Windows dev PC, the Mac in Melbourne, etc) can point at its own folders
# without touching tracked code. If config.py doesn't exist, the script
# falls back to the repo-relative "inputs"/"outputs" folders.

# Windows example:
# INPUT_DIRECTORY = r"C:\DictationDrop\inputs"
# OUTPUT_DIRECTORY = r"C:\DictationDrop\outputs"

# macOS example:
# INPUT_DIRECTORY = "/Users/you/DictationDrop/inputs"
# OUTPUT_DIRECTORY = "/Users/you/DictationDrop/outputs"

INPUT_DIRECTORY = "/path/to/inputs"
OUTPUT_DIRECTORY = "/path/to/outputs"

# Optional: where processed .wav/.wav.xml pairs are moved (default: ./archive)
# ARCHIVE_DIRECTORY = "/path/to/archive"
