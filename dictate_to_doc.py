import os
import re
import time
import shutil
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

LOG_DIRECTORY = os.path.abspath("logs")
LOG_LEVEL = "INFO"          # change to "DEBUG" for verbose troubleshooting output
LOG_RETENTION_DAYS = 180    # how many daily log files to keep

OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL_NAME = "llama3"

os.makedirs(INPUT_DIRECTORY, exist_ok=True)
os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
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
AI_DEVICE, AI_COMPUTE = hardware_setup.get_device_config()

from faster_whisper import WhisperModel

logger.info(f"Loading Whisper large-v3 model onto {AI_DEVICE.upper()}...")
whisper_engine = WhisperModel("large-v3", device=AI_DEVICE, compute_type=AI_COMPUTE)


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
            response = requests.post(OLLAMA_API_URL, json=request_payload, timeout=30)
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


def build_output_basename(patient_name):
    """Sanitizes the LLM-derived patient name for safe use in a file path, and
    appends a timestamp so repeat visits or same-named patients never
    overwrite a prior transcription."""
    safe_name = _UNSAFE_FILENAME_CHARS_RE.sub("", patient_name) or "Unknown_Patient"
    timestamp = datetime.now(MELBOURNE_TZ).strftime("%Y%m%d_%H%M%S")
    return f"{safe_name}_{timestamp}"


def mark_olympus_file_completed(xml_file_path):
    """Updates the internal Olympus XML sidecar status to 'Transcribed'."""
    try:
        xml_tree = ET.parse(xml_file_path)
        xml_root = xml_tree.getroot()
        
        status_element = xml_root.find(".//Status")
        if status_element is None:
            header_element = xml_root.find(".//Header")
            if header_element is not None:
                status_element = ET.SubElement(header_element, "Status")
        
        if status_element is not None:
            status_element.text = "Transcribed"
            
        xml_tree.write(xml_file_path, encoding="utf-8", xml_declaration=True)
    except Exception:
        logger.exception(f"Failed to update metadata XML: {xml_file_path}")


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


class OlympusDropHandler(FileSystemEventHandler):
    """Monitors, processes, and purges the input directory."""
    
    def on_created(self, event):
        if event.is_directory or not event.src_path.lower().endswith('.xml'):
            return
            
        xml_path = event.src_path
        wav_path = os.path.splitext(xml_path)[0] + ".wav"

        if not wait_for_stable_file(wav_path):
            logger.warning(f"No stable .wav found for {os.path.basename(xml_path)}; skipping.")
            return

        logger.info(f"Processing: {os.path.basename(wav_path)}")

        try:
            # Transcribe
            audio_segments, _ = whisper_engine.transcribe(wav_path, beam_size=5)
            transcript = "".join(segment.text for segment in audio_segments).strip()

            # Identify patient name
            patient_name = extract_patient_name(transcript)

            # Define outputs (sanitized + timestamped so repeat/same-name
            # patients don't overwrite each other, and LLM output can't
            # escape OUTPUT_DIRECTORY)
            output_basename = build_output_basename(patient_name)
            target_wav = os.path.join(OUTPUT_DIRECTORY, f"{output_basename}.wav")
            target_txt = os.path.join(OUTPUT_DIRECTORY, f"{output_basename}.txt")
            target_xml = os.path.join(OUTPUT_DIRECTORY, f"{output_basename}.xml")

            # Update Metadata
            mark_olympus_file_completed(xml_path)

            with open(target_txt, "w", encoding="utf-8") as f:
                f.write(transcript)

            # Move (not copy+delete) into place - atomic on the same volume,
            # and avoids doubling disk usage for large .wav files.
            shutil.move(wav_path, target_wav)
            shutil.move(xml_path, target_xml)
            logger.info(f"Successfully transcribed: {output_basename}")

        except Exception:
            # Never let one bad file kill the watcher thread; source files are
            # only removed on the success path above, so they're safely left
            # in place here for manual review.
            logger.exception(f"Failed to process {os.path.basename(wav_path)}")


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
    new_observer.schedule(OlympusDropHandler(), INPUT_DIRECTORY, recursive=False)
    new_observer.start()
    return new_observer


if __name__ == "__main__":
    logger.info(f"Monitoring: {INPUT_DIRECTORY}")
    logger.info(f"Outputs will be written to: {OUTPUT_DIRECTORY}")

    wait_for_ollama()

    observer = start_observer()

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