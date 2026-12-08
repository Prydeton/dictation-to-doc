import argparse
import importlib
import logging
import os
import platform
import re
import shutil
import signal
import threading
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import requests

import hardware_setup
import letter_editor
import letter_review
from state_store import MAX_ATTEMPTS, StateStore, dictation_key, legacy_guid_key
from transcript_formatter import format_transcript

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIRECTORY = os.path.join(BASE_DIR, "logs")
LOG_LEVEL = "INFO"          # change to "DEBUG" for verbose troubleshooting output
LOG_RETENTION_DAYS = 180    # how many daily log files to keep

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_API_URL = f"{OLLAMA_BASE_URL}/api/generate"

DEFAULT_SPEECH_TO_TEXT_MODEL = "large-v3"
DEFAULT_EDITOR_MODEL = "gemma4:12b"
DEFAULT_EXCLUDE_DIRECTORIES = ("Finished", "Repository")
DEFAULT_POLL_INTERVAL_SECONDS = 15

# Terms Whisper should expect; also tracked by the review report.
VOCABULARY_FILE = os.path.join(BASE_DIR, "vocabulary.txt")

# Only used if READ_ONLY_INPUTS is explicitly set to False in config.py.
MARK_TRANSCRIPTION_COMPLETED = True

MELBOURNE_TZ = ZoneInfo("Australia/Melbourne")
logger = logging.getLogger("dictate_to_doc")


class MelbourneFormatter(logging.Formatter):
    """Formats log timestamps in Melbourne local time, regardless of the
    machine's own system timezone."""

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=MELBOURNE_TZ)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.isoformat(timespec="seconds")


def configure_logging(log_filename="watcher.log"):
    os.makedirs(LOG_DIRECTORY, exist_ok=True)
    logger.setLevel(LOG_LEVEL)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    formatter = MelbourneFormatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = TimedRotatingFileHandler(
        os.path.join(LOG_DIRECTORY, log_filename),
        when="midnight",
        backupCount=LOG_RETENTION_DAYS,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


@dataclass
class RuntimeConfig:
    input_dir: str
    output_dir: str
    archive_dir: str
    exclude_dirs: tuple
    read_only_inputs: bool
    link_document_in_xml: bool
    linked_document_base_path: str
    speech_to_text_model: str
    editor_model: str
    edit_letter_with_ollama: bool
    poll_interval_seconds: int
    state_db_path: str
    log_filename: str
    local_mode: bool


def load_runtime_config(local_mode=False):
    """Loads settings from local config.py (if present).

    In local_mode (--local), folders and state DB are always forced to the
    repo-local inputs/outputs/state-test.db with READ_ONLY_INPUTS=True so test
    runs can never touch live clinic folders, while still mirroring the models
    configured in config.py.
    """
    cfg = None
    try:
        cfg = importlib.import_module("config")
    except ImportError:
        cfg = None

    def get(name, default):
        return getattr(cfg, name, default) if cfg is not None else default

    speech_model = get("SPEECH_TO_TEXT_MODEL", DEFAULT_SPEECH_TO_TEXT_MODEL)
    # Support both EDITOR_MODEL and legacy OLLAMA_MODEL_NAME in config.py
    editor_model = get("EDITOR_MODEL", get("OLLAMA_MODEL_NAME", DEFAULT_EDITOR_MODEL))
    edit_with_ollama = bool(get("EDIT_LETTER_WITH_OLLAMA", True))
    poll_interval = int(get("POLL_INTERVAL_SECONDS", DEFAULT_POLL_INTERVAL_SECONDS))

    if local_mode:
        return RuntimeConfig(
            input_dir=os.path.join(BASE_DIR, "inputs"),
            output_dir=os.path.join(BASE_DIR, "outputs"),
            archive_dir=os.path.join(BASE_DIR, "archive"),
            exclude_dirs=tuple(DEFAULT_EXCLUDE_DIRECTORIES),
            read_only_inputs=True,
            link_document_in_xml=False,
            linked_document_base_path="",
            speech_to_text_model=speech_model,
            editor_model=editor_model,
            edit_letter_with_ollama=edit_with_ollama,
            poll_interval_seconds=min(poll_interval, 5),
            state_db_path=os.path.join(BASE_DIR, "state-test.db"),
            log_filename="test.log",
            local_mode=True,
        )

    input_dir = os.path.abspath(get("INPUT_DIRECTORY", os.path.join(BASE_DIR, "inputs")))
    output_dir = os.path.abspath(get("OUTPUT_DIRECTORY", os.path.join(BASE_DIR, "outputs")))
    archive_dir = os.path.abspath(get("ARCHIVE_DIRECTORY", os.path.join(BASE_DIR, "archive")))
    exclude_dirs = tuple(get("EXCLUDE_DIRECTORIES", DEFAULT_EXCLUDE_DIRECTORIES))
    # Default True: never move or delete live clinic files unless explicitly opted out.
    read_only_inputs = bool(get("READ_ONLY_INPUTS", True))
    link_document_in_xml = bool(get("LINK_DOCUMENT_IN_XML", False))
    linked_document_base_path = str(get("LINKED_DOCUMENT_BASE_PATH", "") or "").strip()

    return RuntimeConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        archive_dir=archive_dir,
        exclude_dirs=exclude_dirs,
        read_only_inputs=read_only_inputs,
        link_document_in_xml=link_document_in_xml,
        linked_document_base_path=linked_document_base_path,
        speech_to_text_model=speech_model,
        editor_model=editor_model,
        edit_letter_with_ollama=edit_with_ollama,
        poll_interval_seconds=poll_interval,
        state_db_path=os.path.join(BASE_DIR, "state.db"),
        log_filename="watcher.log",
        local_mode=False,
    )


MLX_WHISPER_REPOS = {
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
}


class MlxWhisperEngine:
    """Thin adapter around mlx_whisper matching faster-whisper's .transcribe() interface."""

    def __init__(self, model_name, mlx_module):
        self.repo_id = model_name if "/" in model_name else MLX_WHISPER_REPOS.get(model_name, model_name)
        self._mlx_whisper = mlx_module

    def transcribe(self, wav_path, beam_size=5, initial_prompt=None):
        kwargs = {"path_or_hf_repo": self.repo_id}
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        result = self._mlx_whisper.transcribe(wav_path, **kwargs)
        text = (result.get("text") or "") if isinstance(result, dict) else ""
        return [SimpleNamespace(text=text)], None


def load_whisper_engine(model_name):
    if platform.system() == "Darwin":
        try:
            import mlx_whisper
            engine = MlxWhisperEngine(model_name, mlx_whisper)
            logger.info(f"Using mlx-whisper on Apple Silicon GPU ({engine.repo_id}).")
            return engine
        except ImportError:
            logger.info("mlx-whisper not installed; falling back to faster-whisper on CPU.")

    ai_device, ai_compute = hardware_setup.get_device_config()
    from faster_whisper import WhisperModel

    logger.info(f"Loading Whisper {model_name} model onto {ai_device.upper()} ({ai_compute})...")
    return WhisperModel(model_name, device=ai_device, compute_type=ai_compute)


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


def extract_patient_name(transcript_text, model_name, max_retries=3, retry_delay_seconds=2):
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
        "model": model_name,
        "prompt": analysis_prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }

    logger.debug(f"Ollama prompt: {analysis_prompt}")

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(OLLAMA_API_URL, json=request_payload, timeout=180)
            if response.status_code == 200:
                raw_name = response.json().get("response", "").strip()
                first_line = next((ln.strip() for ln in raw_name.splitlines() if ln.strip()), "")
                logger.debug(f"Ollama response: {raw_name}")
                if first_line:
                    return first_line.replace(" ", "_").replace(".", "").replace(",", "")
            else:
                logger.warning(f"Ollama returned HTTP {response.status_code} (attempt {attempt}/{max_retries})")
        except (requests.exceptions.RequestException, ValueError) as e:
            logger.warning(f"Ollama request failed (attempt {attempt}/{max_retries}): {e}")

        if attempt < max_retries:
            time.sleep(retry_delay_seconds)

    return "Unknown_Patient"


_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]")


def clean_comment_patient_name(comment):
    """Strips reception notes appended after ' - ' in the Olympus <comment>
    field (e.g. 'Jane Citizen - Ian please check' -> 'Jane Citizen')."""
    text = (comment or "").strip()
    if " - " in text:
        text = text.split(" - ", 1)[0].strip()
    return text


def build_mirrored_output_paths(wav_path, input_dir, output_dir):
    """Mirrors the subfolder structure of `wav_path` under `output_dir` and
    names the outputs after the original audio stem (e.g. 'Ian/IAN 0891.wav'
    -> '<output_dir>/Ian/IAN 0891.txt' and 'IAN 0891-report.txt').

    Adds ' (2)', ' (3)'... if that filename already exists so nothing is ever
    overwritten.
    """
    rel_dir = os.path.dirname(os.path.relpath(wav_path, input_dir))
    target_dir = os.path.join(output_dir, rel_dir) if rel_dir and rel_dir != "." else output_dir
    stem = os.path.splitext(os.path.basename(wav_path))[0]

    basename = stem
    counter = 2
    while any(
        os.path.exists(os.path.join(target_dir, basename + suffix))
        for suffix in (".txt", "-report.txt")
    ):
        basename = f"{stem} ({counter})"
        counter += 1

    return (
        target_dir,
        basename,
        os.path.join(target_dir, f"{basename}.txt"),
        os.path.join(target_dir, f"{basename}-report.txt"),
    )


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
        "guid": _xml_text(root, "./dictation/guid"),
        "created_date": _xml_text(root, "./dictation/created_date"),
        "transcription_completed": _xml_text(root, "./dictation/transcription_completed"),
        "status": _xml_text(root, "./dictation/dictation_status/status"),
    }


def is_already_transcribed_in_xml(metadata):
    """Returns True if Olympus already recorded a <transcription_completed>
    timestamp. Note: <status>3</status> with <process>0</process> means
    'dictation finished, awaiting transcription', so we must NOT skip on
    status=='3' alone."""
    return bool(metadata.get("transcription_completed"))


_EMPTY_LINKED_ITEM_RE = re.compile(
    rb"(<linked_item>)(?P<ws1>\s*)"
    rb"(?:<path>\s*</path>|<path\s*/>)(?P<ws2>\s*)"
    rb"(?:<name>\s*</name>|<name\s*/>)(?P<ws3>\s*)"
    rb"(</linked_item>)"
)


def build_windows_linked_dir(base_windows_path, wav_path, input_dir):
    """Builds the Windows directory path for <linked_item><path>, mirroring
    any subfolder under `input_dir` using backslashes."""
    base = base_windows_path.rstrip("\\/")
    rel_dir = os.path.dirname(os.path.relpath(wav_path, input_dir))
    if not rel_dir or rel_dir == ".":
        return base
    win_rel = rel_dir.replace("/", "\\").strip("\\")
    return f"{base}\\{win_rel}"


def link_dss_document(xml_file_path, windows_dir_path, doc_filename):
    """Surgically fills an empty <linked_item> block in an Olympus .wav.xml
    so the transcribed document appears in the Olympus GUI 'Document' column.

    Leaves every other byte of the XML (including UTF-8 BOM, CRLF line endings,
    and all other elements) byte-for-byte identical. If <linked_item> is missing,
    already populated, or ambiguous, the file is left untouched.
    """
    with open(xml_file_path, "rb") as f:
        original = f.read()

    matches = list(_EMPTY_LINKED_ITEM_RE.finditer(original))
    if len(matches) != 1:
        logger.info(
            f"Not linking {os.path.basename(xml_file_path)}: <linked_item> "
            f"is missing, already populated, or ambiguous; XML left unchanged."
        )
        return False

    m = matches[0]
    escaped_path = xml_escape(windows_dir_path).encode("utf-8")
    escaped_name = xml_escape(doc_filename).encode("utf-8")
    replacement = (
        m.group(1)
        + m.group("ws1")
        + b"<path>" + escaped_path + b"</path>"
        + m.group("ws2")
        + b"<name>" + escaped_name + b"</name>"
        + m.group("ws3")
        + m.group(5)
    )
    updated = original[:m.start()] + replacement + original[m.end():]

    # Safety checks: must remain valid XML, and swapping back must reproduce original byte-for-byte.
    ET.fromstring(updated)
    if updated.replace(replacement, m.group(0), 1) != original:
        raise RuntimeError("XML edit would change more than <linked_item>; aborting")

    temp_path = xml_file_path + ".tmp"
    try:
        with open(temp_path, "wb") as f:
            f.write(updated)
        os.replace(temp_path, xml_file_path)
    except Exception:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        raise
    return True


_EMPTY_TRANSCRIPTION_COMPLETED_RE = re.compile(
    rb"<transcription_completed>\s*</transcription_completed>|<transcription_completed\s*/>"
)


def mark_dss_transcription_completed(xml_file_path):
    """Fills the empty <transcription_completed> element with the current
    Melbourne time, in DSS Player's own timestamp format.

    Only ever called when READ_ONLY_INPUTS = False and MARK_TRANSCRIPTION_COMPLETED = True."""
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

    ET.fromstring(updated)
    if updated.replace(replacement, matches[0], 1) != original:
        raise RuntimeError("XML edit would change more than <transcription_completed>; aborting")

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
            try:
                size = os.path.getsize(file_path)
            except OSError:
                size = -1
            if size == last_size and size > 0:
                stable_count += 1
                if stable_count >= stable_checks:
                    return True
            else:
                stable_count = 0
            last_size = size
        time.sleep(poll_interval_seconds)

    return False


def discover_pairs(input_dir, exclude_dirs=DEFAULT_EXCLUDE_DIRECTORIES, extra_exclude_paths=()):
    """Recursively finds (wav_path, xml_path) pairs under `input_dir`,
    pruning excluded directory names (case-insensitive, e.g. Finished,
    Repository) and any explicitly excluded absolute paths."""
    excluded_names = {d.strip().lower() for d in exclude_dirs if d.strip()}
    excluded_abs = {os.path.abspath(p) for p in extra_exclude_paths if p}
    pairs = []

    def _on_walk_error(err):
        raise err

    for root, dirs, files in os.walk(input_dir, onerror=_on_walk_error):
        # Prune excluded folders in-place so os.walk never descends into them
        # (e.g., Finished/ with 1,000+ archived files).
        dirs[:] = sorted(
            d for d in dirs
            if d.lower() not in excluded_names
            and not d.startswith(".")
            and os.path.abspath(os.path.join(root, d)) not in excluded_abs
        )
        file_lookup = {name.lower(): name for name in files}
        for name in sorted(files):
            lower = name.lower()
            if not lower.endswith(".wav.xml"):
                continue
            wav_lower = lower[:-len(".xml")]
            wav_name = file_lookup.get(wav_lower)
            if wav_name:
                pairs.append((os.path.join(root, wav_name), os.path.join(root, name)))

    return pairs


def archive_destinations(wav_path, xml_path, archive_dir):
    """Archive paths that keep the original file names. If a pair with the
    same name was archived before, adds ' (2)', ' (3)'... so nothing in the
    archive is overwritten."""
    wav_name = os.path.basename(wav_path)
    xml_suffix = os.path.basename(xml_path)[len(wav_name):]
    stem, ext = os.path.splitext(wav_name)
    candidate, counter = wav_name, 2
    while os.path.exists(os.path.join(archive_dir, candidate)) or os.path.exists(
        os.path.join(archive_dir, candidate + xml_suffix)
    ):
        candidate = f"{stem} ({counter}){ext}"
        counter += 1
    return (
        os.path.join(archive_dir, candidate),
        os.path.join(archive_dir, candidate + xml_suffix),
    )


def process_pair(wav_path, xml_path, *, config, state_store, whisper_engine, wait_fn=wait_for_stable_file):
    """Processes a single (wav_path, xml_path) pair.

    When config.read_only_inputs is True (the default), INPUT_DIRECTORY is
    strictly read-only: wav_path and xml_path are never moved, deleted, or
    modified.
    """
    try:
        metadata = read_dss_metadata(xml_path)
    except FileNotFoundError:
        logger.info(f"{os.path.basename(xml_path)} was moved/removed before processing; skipping.")
        return False
    except ET.ParseError:
        # Olympus may have been mid-write; wait briefly for stability and retry once.
        if wait_fn(xml_path):
            try:
                metadata = read_dss_metadata(xml_path)
            except FileNotFoundError:
                logger.info(f"{os.path.basename(xml_path)} was moved/removed before processing; skipping.")
                return False
            except (ET.ParseError, OSError) as e:
                logger.warning(f"Could not parse {os.path.basename(xml_path)} ({e}); will retry on next poll.")
                return False
        else:
            logger.warning(f"{os.path.basename(xml_path)} not ready to parse; will retry on next poll.")
            return False
    except OSError as e:
        logger.warning(f"Could not read {os.path.basename(xml_path)} ({e}); skipping.")
        return False

    if is_already_transcribed_in_xml(metadata):
        return False

    key = dictation_key(metadata, wav_path)
    old_guid = legacy_guid_key(metadata)
    if state_store.should_skip(key) or (old_guid and state_store.should_skip(old_guid)):
        return False

    if not (wait_fn(xml_path) and wait_fn(wav_path)):
        logger.warning(f"{os.path.basename(wav_path)} pair never stabilised; will retry on next poll.")
        return False

    # Re-read metadata after stability wait in case XML was still finishing.
    try:
        metadata = read_dss_metadata(xml_path)
    except FileNotFoundError:
        logger.info(f"{os.path.basename(xml_path)} was moved/removed before processing; skipping.")
        return False
    except (ET.ParseError, OSError) as e:
        logger.warning(f"Could not re-read {os.path.basename(xml_path)} ({e}); skipping.")
        return False

    if is_already_transcribed_in_xml(metadata):
        return False

    key = dictation_key(metadata, wav_path)
    old_guid = legacy_guid_key(metadata)
    if state_store.should_skip(key) or (old_guid and state_store.should_skip(old_guid)):
        return False

    rel_source = os.path.relpath(wav_path, config.input_dir)
    logger.info(
        f"Processing: {rel_source} (author {metadata['author_id'] or '?'}, "
        f"work type {metadata['work_type'] or '?'}, job {metadata['job_number'] or '?'}, "
        f"guid {metadata['guid'] or 'none'})"
    )

    try:
        vocabulary = letter_review.load_vocabulary(VOCABULARY_FILE)
        started_whisper = time.time()
        audio_segments, _ = whisper_engine.transcribe(
            wav_path, beam_size=5, initial_prompt=build_whisper_prompt(vocabulary)
        )
        transcript = "".join(segment.text for segment in audio_segments).strip()
        stt_seconds = time.time() - started_whisper
        logger.info(f"Transcribed {os.path.basename(wav_path)} in {stt_seconds:.0f}s.")

        patient_name = clean_comment_patient_name(metadata["patient_name"])
        if patient_name:
            logger.info("Patient name taken from XML <comment>.")
        else:
            logger.info("XML <comment> is empty; extracting patient name with Ollama.")
            patient_name = extract_patient_name(transcript, config.editor_model)

        target_dir, output_basename, target_txt, target_report = build_mirrored_output_paths(
            wav_path, config.input_dir, config.output_dir
        )
        os.makedirs(target_dir, exist_ok=True)

        letter, model_notes, edit_error, editor_seconds = None, [], None, None
        if config.edit_letter_with_ollama:
            logger.info(f"Editing letter with {config.editor_model}...")
            started_llm = time.time()
            try:
                letter, model_notes = letter_editor.edit_letter(
                    transcript, metadata, patient_name,
                    api_base_url=OLLAMA_BASE_URL, model_name=config.editor_model,
                )
                editor_seconds = time.time() - started_llm
                logger.info(f"Letter edited in {editor_seconds:.0f}s.")
            except letter_editor.LetterEditError as e:
                edit_error = str(e)
                logger.warning(f"Letter edit failed ({edit_error}); writing unedited transcript.")
        else:
            edit_error = "model editing is switched off (EDIT_LETTER_WITH_OLLAMA = False)"

        if letter is None:
            letter = format_transcript(transcript)

        audio_label = os.path.basename(wav_path)
        if not config.read_only_inputs:
            os.makedirs(config.archive_dir, exist_ok=True)
            archive_wav, archive_xml = archive_destinations(wav_path, xml_path, config.archive_dir)
            audio_label = os.path.basename(archive_wav)

        checks = letter_review.run_checks(transcript, letter, vocabulary)
        report = letter_review.build_report(
            raw_text=transcript,
            letter_text=letter,
            checks=checks,
            metadata={**metadata, "patient_name": metadata["patient_name"] or patient_name},
            letter_filename=os.path.basename(target_txt),
            audio_filename=audio_label,
            model_name=config.editor_model,
            model_notes=model_notes,
            edit_error=edit_error,
            generated_at=datetime.now(MELBOURNE_TZ).strftime("%Y-%m-%d %H:%M"),
        )

        # "x" mode refuses to overwrite an existing output file.
        with open(target_txt, "x", encoding="utf-8") as f:
            f.write(letter)
        with open(target_report, "x", encoding="utf-8") as f:
            f.write(report)

        status = report.split("STATUS: ", 1)[1].split("\n", 1)[0]
        state_store.mark_completed(
            key, rel_source, metadata["author_id"], metadata["job_number"], f"{output_basename}.txt"
        )
        state_store.record_transcription(
            key=key,
            source_wav_path=wav_path,
            source_xml_path=xml_path,
            author_id=metadata["author_id"],
            work_type=metadata["work_type"],
            job_number=metadata["job_number"],
            output_letter_path=target_txt,
            output_report_path=target_report,
            review_status=status,
            stt_model=config.speech_to_text_model,
            editor_model=config.editor_model if config.edit_letter_with_ollama else "(disabled)",
            stt_seconds=stt_seconds,
            editor_seconds=editor_seconds,
        )

        # Optional Phase 2: link the generated .txt back into Olympus's <linked_item>
        # (only touches an empty <linked_item>; never moves or deletes the XML).
        linked_note = ""
        if config.link_document_in_xml and config.linked_document_base_path:
            win_dir = build_windows_linked_dir(config.linked_document_base_path, wav_path, config.input_dir)
            try:
                if link_dss_document(xml_path, win_dir, f"{output_basename}.txt"):
                    linked_note = f", linked in XML -> {win_dir}\\{output_basename}.txt"
            except FileNotFoundError:
                logger.info(f"{os.path.basename(xml_path)} was moved before linking; transcription still saved.")
            except Exception:
                logger.exception(f"Failed to link document in {os.path.basename(xml_path)} (file unchanged)")

        # Strict read-only guard: never move/delete source files unless READ_ONLY_INPUTS = False.
        if not config.read_only_inputs:
            shutil.move(wav_path, archive_wav)
            shutil.move(xml_path, archive_xml)
            if MARK_TRANSCRIPTION_COMPLETED:
                try:
                    mark_dss_transcription_completed(archive_xml)
                except Exception:
                    logger.exception(f"Failed to mark {os.path.basename(archive_xml)} as transcribed (file unchanged)")

        mode_note = (
            f"originals kept in place{linked_note}"
            if config.read_only_inputs
            else f"archived as {audio_label}"
        )
        logger.info(f"Completed: {output_basename}.txt + report [{status}] ({mode_note})")
        return True

    except Exception as exc:
        attempts = state_store.record_failure(
            key, rel_source, metadata["author_id"], metadata["job_number"], exc
        )
        extra = " (max retries reached; will not retry automatically)" if attempts >= MAX_ATTEMPTS else ""
        logger.exception(f"Failed to process {rel_source} (attempt {attempts}/{MAX_ATTEMPTS}){extra}")
        return False


def seed_existing_pairs(config, state_store):
    """Records all currently visible dictation pairs as 'seeded' so they won't
    be transcribed on the next run. Strictly read-only."""
    if not os.path.isdir(config.input_dir):
        logger.error(f"Input directory does not exist: {config.input_dir}")
        return 0
    pairs = discover_pairs(
        config.input_dir,
        exclude_dirs=config.exclude_dirs,
        extra_exclude_paths=(config.output_dir, config.archive_dir),
    )
    seeded = 0
    for wav_path, xml_path in pairs:
        try:
            metadata = read_dss_metadata(xml_path)
        except (ET.ParseError, OSError):
            continue
        key = dictation_key(metadata, wav_path)
        if not state_store.should_skip(key):
            rel_source = os.path.relpath(wav_path, config.input_dir)
            state_store.mark_seeded(key, rel_source, metadata["author_id"], metadata["job_number"])
            seeded += 1
    logger.info(f"Seeded {seeded} existing dictation(s) in {os.path.basename(config.state_db_path)} (scanned {len(pairs)} pairs).")
    return seeded


def wait_for_ollama(timeout_seconds=60, poll_interval_seconds=3):
    """Blocks briefly at startup until Ollama responds, avoiding a race where
    the watcher starts (e.g. via launchd) before `ollama serve` is ready."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            if requests.get(OLLAMA_BASE_URL, timeout=5).ok:
                logger.info("Ollama is reachable.")
                return True
        except requests.exceptions.RequestException:
            pass
        logger.warning("Waiting for Ollama to become available...")
        time.sleep(poll_interval_seconds)

    logger.error("Ollama did not respond in time; continuing anyway (letters will fall back to raw formatting until reachable).")
    return False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Local medical dictation transcriber & letter formatter.")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Test mode: ignore prod folder paths and use local ./inputs, ./outputs, and ./state-test.db.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Scan once, process any pending dictations, and exit.",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Mark existing dictations in INPUT_DIRECTORY as already seen without transcribing, then exit.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = load_runtime_config(local_mode=args.local)
    configure_logging(config.log_filename)

    mode_label = "TEST (--local)" if config.local_mode else "PROD"
    logger.info(f"Starting dictate_to_doc in {mode_label} mode")
    logger.info(f"  Input:       {config.input_dir} (read_only={config.read_only_inputs}, excluding={list(config.exclude_dirs)})")
    logger.info(f"  Output:      {config.output_dir}")
    logger.info(f"  XML link:    enabled={config.link_document_in_xml}, base={config.linked_document_base_path or '(none)'}")
    logger.info(f"  State DB:    {config.state_db_path}")
    logger.info(f"  STT model:   {config.speech_to_text_model}")
    logger.info(f"  LLM model:   {config.editor_model} (enabled={config.edit_letter_with_ollama})")

    if config.local_mode:
        os.makedirs(config.input_dir, exist_ok=True)
        os.makedirs(config.output_dir, exist_ok=True)

    state_store = StateStore(config.state_db_path)

    if args.seed:
        seed_existing_pairs(config, state_store)
        return

    if wait_for_ollama() and config.edit_letter_with_ollama:
        if not letter_editor.ensure_model_available(OLLAMA_BASE_URL, config.editor_model):
            logger.error(f"Model {config.editor_model} unavailable; letters will be written unedited.")

    whisper_engine = load_whisper_engine(config.speech_to_text_model)

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        logger.info(f"Received signal {signum}; shutting down cleanly...")
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    input_missing_logged = False

    while not stop_event.is_set():
        if not os.path.isdir(config.input_dir):
            if not input_missing_logged:
                logger.warning(f"Input directory not available yet (NAS disconnected?): {config.input_dir}")
                input_missing_logged = True
        else:
            if input_missing_logged:
                logger.info(f"Input directory is available again: {config.input_dir}")
                input_missing_logged = False
            try:
                pairs = discover_pairs(
                    config.input_dir,
                    exclude_dirs=config.exclude_dirs,
                    extra_exclude_paths=(config.output_dir, config.archive_dir),
                )
            except OSError as e:
                logger.warning(f"Error scanning {config.input_dir}: {e}")
                pairs = []

            for wav_path, xml_path in pairs:
                if stop_event.is_set():
                    break
                process_pair(
                    wav_path,
                    xml_path,
                    config=config,
                    state_store=state_store,
                    whisper_engine=whisper_engine,
                )

        if args.once:
            break
        stop_event.wait(config.poll_interval_seconds)

    logger.info("Stopped.")


if __name__ == "__main__":
    main()
