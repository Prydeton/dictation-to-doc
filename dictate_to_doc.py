import os
import re
import time
import shutil
import threading
import logging
import xml.etree.ElementTree as ET
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from zoneinfo import ZoneInfo

import requests
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# INPUT_DIRECTORY / OUTPUT_DIRECTORY can point anywhere on disk (e.g. outside
# this repo, a shared drive, etc). Set them in a local config.py (see
# config.example.py) - it's gitignored so machine-specific paths never get
# committed. Falls back to repo-relative folders if config.py doesn't exist.
try:
    from config import INPUT_DIRECTORY, OUTPUT_DIRECTORY
except ImportError:
    INPUT_DIRECTORY = os.path.abspath("inputs")
    OUTPUT_DIRECTORY = os.path.abspath("outputs")

# Processed .wav/.wav.xml pairs are moved here. Optional in config.py.
try:
    from config import ARCHIVE_DIRECTORY
except ImportError:
    ARCHIVE_DIRECTORY = os.path.abspath("archive")

LOG_DIRECTORY = os.path.abspath("logs")
LOG_LEVEL = "INFO"          # change to "DEBUG" for verbose troubleshooting output
LOG_RETENTION_DAYS = 180    # how many daily log files to keep

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_API_URL = f"{OLLAMA_BASE_URL}/api/generate"
# Local model that edits each transcript into a finished letter (and finds the
# patient name if the XML <comment> is blank). Downloaded automatically on
# first start. Alternatives to try on a 24GB Mac: "gemma4:26b", "qwen3.6:27b".
OLLAMA_MODEL_NAME = "gpt-oss:20b"

# Set to False to skip the model edit and output the raw transcript with basic
# formatting only (a review report is still written).
EDIT_LETTER_WITH_OLLAMA = True

# Terms Whisper should expect; also tracked by the review report.
VOCABULARY_FILE = os.path.abspath("vocabulary.txt")

os.makedirs(INPUT_DIRECTORY, exist_ok=True)
os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
os.makedirs(ARCHIVE_DIRECTORY, exist_ok=True)
os.makedirs(LOG_DIRECTORY, exist_ok=True)

MELBOURNE_TZ = ZoneInfo("Australia/Melbourne")


class MelbourneFormatter(logging.Formatter):
    """Formats log timestamps in Melbourne local time, regardless of the
    machine's own system timezone (this is developed on Windows, but runs on
    a Mac in Melbourne)."""

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=MELBOURNE_TZ)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.isoformat(timespec="seconds")


logger = logging.getLogger("dictate_to_doc")
logger.setLevel(LOG_LEVEL)

_formatter = MelbourneFormatter("%(asctime)s [%(levelname)s] %(message)s")

_file_handler = TimedRotatingFileHandler(
    os.path.join(LOG_DIRECTORY, "watcher.log"),
    when="midnight",
    backupCount=LOG_RETENTION_DAYS,
    encoding="utf-8",
)
_file_handler.setFormatter(_formatter)
logger.addHandler(_file_handler)

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_formatter)
logger.addHandler(_console_handler)

import hardware_setup
import letter_editor
import letter_review
from transcript_formatter import format_transcript
AI_DEVICE, AI_COMPUTE = hardware_setup.get_device_config()

from faster_whisper import WhisperModel

logger.info(f"Loading Whisper large-v3 model onto {AI_DEVICE.upper()}...")
whisper_engine = WhisperModel("large-v3", device=AI_DEVICE, compute_type=AI_COMPUTE)


def build_whisper_prompt(terms, max_chars=700):
    """Whisper's "initial prompt" biases it towards these spellings. It only
    reads a couple of hundred tokens, so keep it short; terms at the top of
    vocabulary.txt win."""
    prompt = "Ophthalmology clinic letter mentioning"
    for i, term in enumerate(terms):
        if len(prompt) + len(term) + 2 > max_chars:
            break
        prompt += (" " if i == 0 else ", ") + term
    return prompt + "."


def extract_patient_name(transcript_text, max_retries=3, retry_delay_seconds=2):
    """Uses a local LLM to cleanly parse out the patient's name from context.

    Retries a few times with a short delay, since Ollama may still be starting up
    (e.g. right after boot) or momentarily unreachable. Falls back to a safe
    default rather than crashing the caller.
    """
    analysis_prompt = f"""
    Extract the patient's name from the following medical dictation transcript.
    Return ONLY the patient's first and last name, separated by an underscore (e.g., John_Doe).
    If no patient name is mentioned, return exactly: Unknown_Patient
    Do not include any other text, punctuation, or explanation.
    
    Transcript: {transcript_text}
    """
    
    request_payload = {
        "model": OLLAMA_MODEL_NAME,
        "prompt": analysis_prompt,
        "stream": False
    }

    logger.debug(f"Ollama prompt: {analysis_prompt}")

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(OLLAMA_API_URL, json=request_payload, timeout=180)
            if response.status_code == 200:
                raw_name = response.json().get("response", "").strip()
                logger.debug(f"Ollama response: {raw_name}")
                return raw_name.replace(" ", "_").replace(".", "").replace(",", "")
            logger.warning(f"Ollama returned HTTP {response.status_code} (attempt {attempt}/{max_retries})")
        except (requests.exceptions.RequestException, ValueError) as e:
            logger.warning(f"Ollama request failed (attempt {attempt}/{max_retries}): {e}")

        if attempt < max_retries:
            time.sleep(retry_delay_seconds)

    return "Unknown_Patient"


_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]")

# Set to False to leave the DSS Player XML completely untouched.
MARK_TRANSCRIPTION_COMPLETED = True


def build_output_basename(patient_name):
    """Sanitizes the patient name for safe use in a file path, appends a
    timestamp, and adds a counter if needed so an existing transcript is
    never overwritten (e.g. two dictations for the same patient in one second)."""
    safe_name = _UNSAFE_FILENAME_CHARS_RE.sub("", re.sub(r"\s+", "_", patient_name.strip())) or "Unknown_Patient"
    timestamp = datetime.now(MELBOURNE_TZ).strftime("%Y%m%d_%H%M%S")
    basename = f"{safe_name}_{timestamp}"

    counter = 2
    while any(
        os.path.exists(os.path.join(OUTPUT_DIRECTORY, basename + suffix))
        for suffix in (".txt", "-report.txt")
    ):
        basename = f"{safe_name}_{timestamp}_{counter}"
        counter += 1
    return basename


def _xml_text(root, path):
    """Returns the stripped text of the element at `path`, or "" if the
    element is missing or empty."""
    element = root.find(path)
    if element is None or element.text is None:
        return ""
    return element.text.strip()


def read_dss_metadata(xml_file_path):
    """Reads the fields we use from a DSS Player Pro (R5) sidecar XML.
    Read-only: never modifies the file."""
    root = ET.parse(xml_file_path).getroot()
    return {
        "patient_name": _xml_text(root, "./dictation/optional_header/comment"),
        "author_id": _xml_text(root, "./dictation/common_header/author_id"),
        "work_type": _xml_text(root, "./dictation/work_type"),
        "job_number": _xml_text(root, "./dictation/job_number"),
    }


_EMPTY_TRANSCRIPTION_COMPLETED_RE = re.compile(
    rb"<transcription_completed>\s*</transcription_completed>|<transcription_completed\s*/>"
)


def mark_dss_transcription_completed(xml_file_path):
    """Fills the empty <transcription_completed> element with the current
    Melbourne time, in DSS Player's own timestamp format.

    This edits the raw bytes of that one element only - the file is not
    re-serialised, so every other field, the formatting and the XML
    declaration stay byte-for-byte identical. If the element is missing,
    already has a value, or appears more than once, the file is left
    untouched."""
    with open(xml_file_path, "rb") as f:
        original = f.read()

    matches = _EMPTY_TRANSCRIPTION_COMPLETED_RE.findall(original)
    if len(matches) != 1:
        logger.info(
            f"Not marking {os.path.basename(xml_file_path)}: <transcription_completed> "
            f"is missing, already filled in, or ambiguous; XML left unchanged."
        )
        return False

    now = datetime.now(MELBOURNE_TZ)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}"
    replacement = f"<transcription_completed>{stamp}</transcription_completed>".encode("ascii")
    updated = _EMPTY_TRANSCRIPTION_COMPLETED_RE.sub(lambda _m: replacement, original, count=1)

    # Safety checks before writing: still well-formed XML, and swapping the
    # new element back for the old one reproduces the original exactly.
    ET.fromstring(updated)
    if updated.replace(replacement, matches[0], 1) != original:
        raise RuntimeError("XML edit would change more than <transcription_completed>; aborting")

    # Write atomically so a crash mid-write can't leave a truncated file.
    temp_path = xml_file_path + ".tmp"
    with open(temp_path, "wb") as f:
        f.write(updated)
    os.replace(temp_path, xml_file_path)
    return True


def wait_for_stable_file(file_path, appear_timeout_seconds=30, poll_interval_seconds=0.5, stable_checks=2):
    """Waits for a file to appear and its size to stop changing, so we don't
    start reading it mid-write (e.g. a slow USB/network copy from the
    dictaphone). Returns False if it never appears/stabilizes in time."""
    deadline = time.time() + appear_timeout_seconds
    last_size = -1
    stable_count = 0

    while time.time() < deadline:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            if size == last_size and size > 0:
                stable_count += 1
                if stable_count >= stable_checks:
                    return True
            else:
                stable_count = 0
            last_size = size
        time.sleep(poll_interval_seconds)

    return False


def find_pair(path):
    """DSS Player writes each dictation as "A.wav" plus a sidecar "A.wav.xml".
    Given either file, returns (wav_path, xml_path) if BOTH are present in
    the input folder, otherwise None."""
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(INPUT_DIRECTORY):
        return None
    lower = path.lower()
    if lower.endswith(".wav.xml"):
        wav_path, xml_path = path[: -len(".xml")], path
    elif lower.endswith(".wav"):
        wav_path = path
        xml_path = next(
            (path + ext for ext in (".xml", ".XML") if os.path.exists(path + ext)), path + ".xml"
        )
    else:
        return None
    if os.path.isfile(wav_path) and os.path.isfile(xml_path):
        return wav_path, xml_path
    return None


def archive_destinations(wav_path, xml_path):
    """Archive paths that keep the original file names. If a pair with the
    same name was archived before (e.g. the dictaphone's numbering wrapped
    round), adds " (2)", " (3)"... so nothing in the archive is overwritten."""
    wav_name = os.path.basename(wav_path)
    xml_suffix = os.path.basename(xml_path)[len(wav_name):]  # ".xml"
    stem, ext = os.path.splitext(wav_name)
    candidate, counter = wav_name, 2
    while os.path.exists(os.path.join(ARCHIVE_DIRECTORY, candidate)) or os.path.exists(
        os.path.join(ARCHIVE_DIRECTORY, candidate + xml_suffix)
    ):
        candidate = f"{stem} ({counter}){ext}"
        counter += 1
    return (
        os.path.join(ARCHIVE_DIRECTORY, candidate),
        os.path.join(ARCHIVE_DIRECTORY, candidate + xml_suffix),
    )


# Serialises processing, so the startup scan and the watcher never handle the
# same dictation at the same time.
_processing_lock = threading.Lock()


def process_dictation(path):
    """Called with either half of a dictation. Once both A.wav and A.wav.xml
    are in the input folder: transcribes the audio, edits it into a letter,
    writes the letter and a review report to OUTPUT_DIRECTORY, then moves the
    original pair into ARCHIVE_DIRECTORY."""
    with _processing_lock:
        pair = find_pair(path)
        if pair is None:
            return  # other half not here yet, or pair already processed
        wav_path, xml_path = pair

        # Both exist; make sure neither is still being copied in.
        if not (wait_for_stable_file(xml_path) and wait_for_stable_file(wav_path)):
            logger.warning(f"{os.path.basename(wav_path)} pair never stabilised; will retry on next change.")
            return

        try:
            metadata = read_dss_metadata(xml_path)
        except ET.ParseError:
            logger.exception(f"Could not parse {os.path.basename(xml_path)}; left in place.")
            return

        logger.info(
            f"Processing: {os.path.basename(wav_path)} (author {metadata['author_id'] or '?'}, "
            f"work type {metadata['work_type'] or '?'}, job {metadata['job_number'] or '?'})"
        )

        try:
            # Transcribe (vocabulary re-read each time, so edits apply without a restart)
            vocabulary = letter_review.load_vocabulary(VOCABULARY_FILE)
            audio_segments, _ = whisper_engine.transcribe(
                wav_path, beam_size=5, initial_prompt=build_whisper_prompt(vocabulary)
            )
            transcript = "".join(segment.text for segment in audio_segments).strip()

            # Patient name: typed into <comment> in DSS; only ask the LLM if
            # that's blank.
            patient_name = metadata["patient_name"]
            if patient_name:
                logger.info("Patient name taken from XML <comment>.")
            else:
                logger.info("XML <comment> is empty; extracting patient name with Ollama.")
                patient_name = extract_patient_name(transcript)

            output_basename = build_output_basename(patient_name)
            target_txt = os.path.join(OUTPUT_DIRECTORY, f"{output_basename}.txt")
            target_report = os.path.join(OUTPUT_DIRECTORY, f"{output_basename}-report.txt")
            archive_wav, archive_xml = archive_destinations(wav_path, xml_path)

            # Edit into a finished letter with the local model; fall back to
            # the raw transcript with basic formatting if that fails.
            letter, model_notes, edit_error = None, [], None
            if EDIT_LETTER_WITH_OLLAMA:
                logger.info(f"Editing letter with {OLLAMA_MODEL_NAME}...")
                started = time.time()
                try:
                    letter, model_notes = letter_editor.edit_letter(
                        transcript, metadata, patient_name,
                        api_base_url=OLLAMA_BASE_URL, model_name=OLLAMA_MODEL_NAME,
                    )
                    logger.info(f"Letter edited in {time.time() - started:.0f}s.")
                except letter_editor.LetterEditError as e:
                    edit_error = str(e)
                    logger.warning(f"Letter edit failed ({edit_error}); writing unedited transcript.")
            else:
                edit_error = "model editing is switched off (EDIT_LETTER_WITH_OLLAMA = False)"
            if letter is None:
                letter = format_transcript(transcript)

            checks = letter_review.run_checks(transcript, letter, vocabulary)
            report = letter_review.build_report(
                raw_text=transcript,
                letter_text=letter,
                checks=checks,
                metadata={**metadata, "patient_name": metadata["patient_name"] or patient_name},
                letter_filename=os.path.basename(target_txt),
                audio_filename=os.path.basename(archive_wav),
                model_name=OLLAMA_MODEL_NAME,
                model_notes=model_notes,
                edit_error=edit_error,
                generated_at=datetime.now(MELBOURNE_TZ).strftime("%Y-%m-%d %H:%M"),
            )

            # "x" mode refuses to overwrite an existing file.
            with open(target_txt, "x", encoding="utf-8") as f:
                f.write(letter)
            with open(target_report, "x", encoding="utf-8") as f:
                f.write(report)

            # Archive the originals under their own names. The XML moves last,
            # so a failure part-way leaves it in inputs/ for review.
            shutil.move(wav_path, archive_wav)
            shutil.move(xml_path, archive_xml)

            if MARK_TRANSCRIPTION_COMPLETED:
                try:
                    mark_dss_transcription_completed(archive_xml)
                except Exception:
                    logger.exception(f"Failed to mark {os.path.basename(archive_xml)} as transcribed (file unchanged)")

            status = report.split("STATUS: ", 1)[1].split("\n", 1)[0]
            logger.info(
                f"Successfully transcribed: {output_basename}.txt + report [{status}] "
                f"(originals archived as {os.path.basename(archive_wav)})"
            )

        except Exception:
            # Never let one bad file kill the watcher thread; source files are
            # only removed on the success path above, so they're safely left
            # in place here for manual review.
            logger.exception(f"Failed to process {os.path.basename(wav_path)}")


class DssDropHandler(FileSystemEventHandler):
    """Reacts to either half of a dictation arriving in the input folder;
    process_dictation only proceeds once both halves are present."""

    def on_created(self, event):
        if not event.is_directory:
            process_dictation(event.src_path)

    def on_moved(self, event):
        # Files moved/renamed into the folder arrive as move events, not creates.
        if not event.is_directory:
            process_dictation(getattr(event, "dest_path", ""))


def process_existing_files():
    """Handles dictations already sitting in the input folder at startup."""
    pending = sorted(
        os.path.join(INPUT_DIRECTORY, name)
        for name in os.listdir(INPUT_DIRECTORY)
        if name.lower().endswith(".wav.xml")
    )
    if pending:
        logger.info(f"Found {len(pending)} dictation(s) already waiting in the input folder.")
    for xml_path in pending:
        process_dictation(xml_path)


def wait_for_ollama(timeout_seconds=60, poll_interval_seconds=3):
    """Blocks briefly at startup until Ollama responds, avoiding a race where
    the watcher starts (e.g. via launchd) before `ollama serve` is ready.
    Gives up after the timeout and continues anyway - transcription doesn't
    depend on it."""
    ollama_base_url = OLLAMA_API_URL.split("/api/")[0]
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        try:
            if requests.get(ollama_base_url, timeout=5).ok:
                logger.info("Ollama is reachable.")
                return True
        except requests.exceptions.RequestException:
            pass
        logger.warning("Waiting for Ollama to become available...")
        time.sleep(poll_interval_seconds)

    logger.error("Ollama did not respond in time; continuing anyway (patient names "
                 "will fall back to 'Unknown_Patient' until it's reachable).")
    return False


def start_observer():
    new_observer = Observer()
    new_observer.schedule(DssDropHandler(), INPUT_DIRECTORY, recursive=False)
    new_observer.start()
    return new_observer


if __name__ == "__main__":
    logger.info(f"Monitoring: {INPUT_DIRECTORY}")
    logger.info(f"Outputs will be written to: {OUTPUT_DIRECTORY}")
    logger.info(f"Processed dictations archived to: {ARCHIVE_DIRECTORY}")

    if wait_for_ollama() and EDIT_LETTER_WITH_OLLAMA:
        if not letter_editor.ensure_model_available(OLLAMA_BASE_URL, OLLAMA_MODEL_NAME):
            logger.error(f"Model {OLLAMA_MODEL_NAME} unavailable; letters will be written unedited.")

    observer = start_observer()
    process_existing_files()

    try:
        while True:
            time.sleep(5)
            if not observer.is_alive():
                # Self-heal: the watchdog backend thread died unexpectedly
                # (e.g. transient OS/file-handle error) - restart it rather
                # than silently monitoring nothing.
                logger.error("File watcher thread died unexpectedly; restarting it...")
                observer = start_observer()
    except KeyboardInterrupt:
        observer.stop()
    observer.join()