"""Uses a local Ollama model to turn a raw dictation transcript into a
finished, save-ready letter.

The model is told to fix grammar, punctuation and obvious mis-hearings, lay
the letter out in paragraphs and carry out dictated typist instructions -
but never to add, remove or change clinical content. Anything it changed but
wasn't sure about, it lists in a NOTES section, which goes into the review
report. letter_review.py then independently checks its work.
"""

import json
import logging
import re

import requests

logger = logging.getLogger("dictate_to_doc")

SYSTEM_PROMPT = """\
You are an experienced medical typist at an Australian ophthalmology practice.
You turn a doctor's dictation (an automatic speech-to-text transcript) into a
finished letter that is ready to save and send.

DO:
- Use Australian English spelling and conventional Australian medical letter style.
- Carry out the doctor's instructions to the typist and remove them from the text,
  e.g. "the letter goes to ...", "copy to ...", "new paragraph", "full stop",
  "open bracket". A carbon copy becomes a line "cc: <name>" at the very end.
- Fix grammar and punctuation, and fix words the speech-to-text clearly misheard
  when the intended word is obvious from context (for example medical terms or
  phrases that sound alike, such as "with a gout to" -> "with regard to").
- Organise the letter into sensible paragraphs (for example history, findings,
  assessment, plan), even if no paragraphs were dictated.
- Write numbers as digits and visual acuity in the form 6/6, 6/9 etc.
- Start with "Dear <recipient>," if a recipient is dictated, followed by a line
  "Re: <patient name>" when the patient is known.
- Include the sign-off only if one was dictated.

NEVER:
- Add, remove or change any clinical fact: every finding, measurement, number,
  dose, drug, eye (left/right/both), negative finding ("no", "not", "nil") and
  plan must be exactly as dictated.
- Invent anything that was not dictated: no letterhead, addresses, dates,
  greetings, sign-off names, diagnoses or recommendations.
- Guess. If you are not sure what the doctor meant, keep the dictated wording.

Reply in exactly this format and nothing else:

=== LETTER ===
<the finished letter>
=== NOTES ===
- "<dictated words>" -> "<what you wrote>": <why you were unsure>
(one line per change you were not completely sure about, or the single word None)
"""

_LETTER_MARK = re.compile(r"^[ \t]*=+[ \t]*LETTER[ \t]*=+[ \t]*$", re.IGNORECASE | re.MULTILINE)
_NOTES_MARK = re.compile(r"^[ \t]*=+[ \t]*NOTES[ \t]*=+[ \t]*$", re.IGNORECASE | re.MULTILINE)


class LetterEditError(Exception):
    pass


def build_user_prompt(transcript, metadata, patient_name):
    details = [
        f"Patient name (from the dictation system): {patient_name or 'not recorded'}",
        f"Author ID: {metadata.get('author_id') or 'not recorded'}",
        f"Work type: {metadata.get('work_type') or 'not recorded'}",
    ]
    return "\n".join(details) + "\n\nDictation transcript:\n\"\"\"\n" + transcript.strip() + "\n\"\"\""


def parse_response(content):
    """Splits the model's reply into (letter, notes). Raises if there's no
    usable letter."""
    letter_mark = _LETTER_MARK.search(content)
    notes_mark = _NOTES_MARK.search(content)
    if letter_mark:
        letter_end = notes_mark.start() if notes_mark and notes_mark.start() > letter_mark.end() else len(content)
        letter = content[letter_mark.end():letter_end]
    else:
        # No markers: accept the whole reply as the letter only if there's no
        # NOTES section to confuse things.
        if notes_mark:
            letter = content[: notes_mark.start()]
        else:
            letter = content
    letter = letter.strip().strip('"').strip()
    letter = re.sub(r"\n{3,}", "\n\n", letter)
    if len(letter.split()) < 3:
        raise LetterEditError("model returned no usable letter")

    notes = []
    if notes_mark:
        for line in content[notes_mark.end():].splitlines():
            line = line.strip().lstrip("-*• ").strip()
            if line and line.rstrip(".").lower() not in ("none", "n/a", "nil"):
                notes.append(line)
    return letter + "\n", notes


def edit_letter(transcript, metadata, patient_name, *, api_base_url, model_name, timeout_seconds=600):
    """Returns (letter, notes). Raises LetterEditError on any failure, so the
    caller can fall back to the unedited transcript."""
    if not transcript.strip():
        raise LetterEditError("empty transcript")

    payload = {
        "model": model_name,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(transcript, metadata, patient_name)},
        ],
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    try:
        response = requests.post(f"{api_base_url}/api/chat", json=payload, timeout=timeout_seconds)
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
    except (requests.exceptions.RequestException, ValueError) as e:
        raise LetterEditError(f"Ollama request failed: {e}") from e

    logger.debug(f"Letter editor raw reply: {content}")
    return parse_response(content)


def ensure_model_available(api_base_url, model_name):
    """Pulls the model through Ollama if it isn't downloaded yet (a one-off,
    multi-GB download). Returns True if the model is available."""
    try:
        tags = requests.get(f"{api_base_url}/api/tags", timeout=10).json().get("models", [])
    except (requests.exceptions.RequestException, ValueError) as e:
        logger.error(f"Could not list Ollama models: {e}")
        return False

    names = {m.get("name") for m in tags} | {m.get("model") for m in tags}
    if model_name in names or f"{model_name}:latest" in names:
        return True

    logger.info(f"Downloading Ollama model {model_name} (one-off, several GB - this can take a while)...")
    try:
        with requests.post(f"{api_base_url}/api/pull", json={"model": model_name}, stream=True, timeout=None) as r:
            r.raise_for_status()
            last_logged = -10
            for line in r.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    logger.error(f"Model download failed: {event['error']}")
                    return False
                total, done = event.get("total"), event.get("completed")
                if total and done:
                    percent = int(done * 100 / total)
                    if percent >= last_logged + 10:
                        logger.info(f"  {model_name}: {percent}% of {total / 1e9:.1f} GB")
                        last_logged = percent
                if event.get("status") == "success":
                    logger.info(f"Model {model_name} downloaded.")
                    return True
    except (requests.exceptions.RequestException, ValueError) as e:
        logger.error(f"Model download failed: {e}")
    return False
