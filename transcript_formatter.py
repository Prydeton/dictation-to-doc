"""Turns a raw Whisper transcript of a dictated letter into readable text.

What it does, in order:

1. Dictated commands: "new paragraph" / "next paragraph" (or "paragraph" said
   on its own), "new line", "full stop", "open bracket" / "close bracket" are
   replaced with the formatting they ask for.
2. Letter structure: the salutation ("Dear Phineas,") and the sign-off
   ("Kind regards,") are put on their own lines, so any instructions dictated
   before the letter ("the letter goes to ... the letter reads") end up in a
   separate first paragraph.
3. Best-effort paragraphs: if the author didn't dictate any paragraph breaks,
   an optional callback (an LLM) is shown the body of the letter as numbered
   sentences and asked only WHICH sentence numbers should start a paragraph.

The LLM never sees or returns the text it is formatting - it only picks break
points - so it cannot change, drop or invent any words. Apart from the
dictated commands in step 1, the words in the output are exactly the words
Whisper produced.
"""

import re

_SPACE_RE = re.compile(r"[ \t]+")

# --- Step 1: dictated commands -------------------------------------------------

_PARAGRAPH_SENTINEL = " "  # Unicode paragraph separator, never in Whisper output
_LINE_SENTINEL = " "       # Unicode line separator

_PARAGRAPH_CMD_RE = re.compile(r"[ \t,;:]*\b(?:new|next)[ \t-]+paragraph\b[ \t,;:.!]*", re.IGNORECASE)
# "Paragraph." said as a sentence on its own (between sentence breaks).
_BARE_PARAGRAPH_CMD_RE = re.compile(r"(?:(?<=[.!?])|^)[ \t]*paragraph[ \t]*[.,!]?(?=[ \t]|$)", re.IGNORECASE)
_NEW_LINE_CMD_RE = re.compile(r"[ \t,;:]*\bnew[ \t-]+line\b[ \t,;:.!]*", re.IGNORECASE)
_FULL_STOP_CMD_RE = re.compile(r"[ \t,;:]*\bfull[ \t-]+stop\b[ \t,;:.]*(\w?)", re.IGNORECASE)
_OPEN_BRACKET_CMD_RE = re.compile(r"[ \t,]*\bopen[ \t-]+(?:bracket|brackets|parenthesis)\b[ \t,]*", re.IGNORECASE)
_CLOSE_BRACKET_CMD_RE = re.compile(r"[ \t,]*\bclose[ \t-]+(?:bracket|brackets|parenthesis)\b", re.IGNORECASE)


def _apply_dictated_commands(text):
    """Returns (text, had_paragraph_commands)."""
    count_before = text.count(_PARAGRAPH_SENTINEL)
    text = _PARAGRAPH_CMD_RE.sub(_PARAGRAPH_SENTINEL, text)
    text = _BARE_PARAGRAPH_CMD_RE.sub(_PARAGRAPH_SENTINEL, text)
    had_paragraphs = text.count(_PARAGRAPH_SENTINEL) > count_before

    text = _NEW_LINE_CMD_RE.sub(_LINE_SENTINEL, text)
    text = _FULL_STOP_CMD_RE.sub(lambda m: ". " + m.group(1).upper(), text)
    text = _OPEN_BRACKET_CMD_RE.sub(" (", text)
    text = _CLOSE_BRACKET_CMD_RE.sub(")", text)
    return text, had_paragraphs


# --- Step 2: letter structure --------------------------------------------------

_TITLE = r"(?:Dr\.?|Doctor|Mr\.?|Mrs\.?|Ms\.?|Miss|Prof\.?|Professor|Sir|Madam)"
_SALUTATION_RE = re.compile(
    rf"\b[Dd]ear[ \t]+(?:{_TITLE}[ \t]+)?[A-Z][\w'/-]*(?:[ \t]+[A-Z][\w'-]*){{0,2}}[ \t]*[,.:]?"
)
_SIGN_OFF_RE = re.compile(
    r"\b(?:yours[ \t]+sincerely|yours[ \t]+faithfully|yours[ \t]+truly|kind[ \t]+regards|"
    r"best[ \t]+regards|warm[ \t]+regards|with[ \t]+best[ \t]+wishes|best[ \t]+wishes)\b[ \t]*[,.]?",
    re.IGNORECASE,
)


def _mark_letter_structure(text):
    """Puts paragraph breaks around the first salutation and the last
    sign-off. Returns (text, salutation_found, sign_off_found)."""
    salutation = _SALUTATION_RE.search(text)
    if salutation:
        line = salutation.group(0).rstrip(" \t.:,") + ","
        text = text[: salutation.start()] + _PARAGRAPH_SENTINEL + line + _PARAGRAPH_SENTINEL + text[salutation.end():]

    sign_offs = list(_SIGN_OFF_RE.finditer(text))
    if sign_offs:
        last = sign_offs[-1]
        line = last.group(0).rstrip(" \t.,")
        line = line[0].upper() + line[1:] + ","
        # Whatever follows the sign-off (usually the author's name) goes on
        # the next line, same paragraph.
        text = text[: last.start()] + _PARAGRAPH_SENTINEL + line + _LINE_SENTINEL + text[last.end():]

    return text, bool(salutation), bool(sign_offs)


# --- Step 3: best-effort paragraphs --------------------------------------------

_ABBREVIATIONS = ("Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "e.g.", "i.e.", "vs.", "approx.", "No.")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z0-9(\"'])")


def split_sentences(paragraph):
    pieces = _SENTENCE_BREAK_RE.split(paragraph)
    sentences = []
    for piece in pieces:
        if sentences and sentences[-1].endswith(_ABBREVIATIONS):
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return [s for s in sentences if s.strip()]


def _apply_suggested_breaks(body, suggest_paragraph_starts):
    """Asks the callback where paragraphs should start and regroups the
    body's sentences accordingly. Falls back to the body unchanged."""
    sentences = split_sentences(body)
    if len(sentences) < 4:
        return [body]
    try:
        starts = suggest_paragraph_starts(sentences)
    except Exception:
        return [body]
    starts = sorted({int(n) for n in (starts or []) if str(n).lstrip("-").isdigit() and 1 < int(n) <= len(sentences)})
    if not starts:
        return [body]

    paragraphs, current = [], []
    for number, sentence in enumerate(sentences, start=1):
        if number in starts and current:
            paragraphs.append(" ".join(current))
            current = []
        current.append(sentence)
    paragraphs.append(" ".join(current))

    # Belt and braces: regrouping must not change the words at all.
    if " ".join(paragraphs).split() != body.split():
        return [body]
    return paragraphs


# --- Tidy-up -------------------------------------------------------------------

def _tidy_paragraph(paragraph, is_letter_line):
    lines = []
    for line in paragraph.split(_LINE_SENTINEL):
        line = _SPACE_RE.sub(" ", line).strip()
        line = re.sub(r"^[,;:.]+\s*", "", line)            # stray punctuation left by a command
        line = re.sub(r"\s+([,;:.!?)])", r"\1", line)       # no space before punctuation
        line = re.sub(r"\(\s+", "(", line)
        line = re.sub(r"([,;:])\s*\.", ".", line)           # ",." -> "."
        line = re.sub(r"\.{2,}", ".", line)
        if line:
            lines.append(line[0].upper() + line[1:])
    if not lines:
        return ""

    if not is_letter_line:
        last = lines[-1]
        if last.endswith((",", ";", ":")):
            lines[-1] = last[:-1] + "."
        elif not last.endswith((".", "!", "?", ")")):
            lines[-1] = last + "."
    return "\n".join(lines)


def format_transcript(raw_text, suggest_paragraph_starts=None):
    """Formats a raw transcript. `suggest_paragraph_starts`, if given, is
    called with a list of sentences and should return the 1-based numbers
    of the sentences that should begin a new paragraph."""
    text = raw_text.replace(_PARAGRAPH_SENTINEL, " ").replace(_LINE_SENTINEL, " ").strip()
    if not text:
        return ""

    text, dictated_paragraphs = _apply_dictated_commands(text)
    text, has_salutation, has_sign_off = _mark_letter_structure(text)

    chunks = [c for c in text.split(_PARAGRAPH_SENTINEL) if _SPACE_RE.sub("", c).strip(" ,.;:")]

    # Identify which chunk is the body (between salutation and sign-off).
    body_index = None
    if not dictated_paragraphs and suggest_paragraph_starts is not None:
        candidates = [
            i for i, c in enumerate(chunks)
            if not _SALUTATION_RE.fullmatch(c.strip()) and not _SIGN_OFF_RE.match(c.strip())
        ]
        if has_salutation:
            salutation_i = next(i for i, c in enumerate(chunks) if _SALUTATION_RE.fullmatch(c.strip()))
            candidates = [i for i in candidates if i > salutation_i]
        if candidates:
            body_index = max(candidates, key=lambda i: len(chunks[i]))

    paragraphs = []
    for i, chunk in enumerate(chunks):
        stripped = chunk.strip()
        is_letter_line = bool(_SALUTATION_RE.fullmatch(stripped) or _SIGN_OFF_RE.match(stripped))
        if i == body_index:
            normalised = _SPACE_RE.sub(" ", chunk).strip()
            for part in _apply_suggested_breaks(normalised, suggest_paragraph_starts):
                paragraphs.append(_tidy_paragraph(part, False))
        else:
            paragraphs.append(_tidy_paragraph(chunk, is_letter_line))

    return "\n\n".join(p for p in paragraphs if p) + "\n"
