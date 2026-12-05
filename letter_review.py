"""Compares the edited letter against the raw Whisper transcript and writes a
plain-text review report highlighting anything a reviewer should check.

None of these checks need a model - they are simple, deterministic text
comparisons, so they can't "hallucinate" a clean bill of health.

Checks:
  * Numbers     - every number/measurement/dose in the dictation is still in
                  the letter, and the letter hasn't gained any new ones.
                  Number words ("six", "fourteen") count the same as digits.
  * Laterality  - mentions of left / right / both / bilateral are unchanged.
  * Negations   - "no", "not", "nil", "without", "denies", "-n't" etc. are
                  unchanged (a lost "not" reverses the meaning).
  * Medical terms - terms from vocabulary.txt (drugs, conditions, tests) that
                  appear in only one of the two texts.
  * Word changes - every place the wording was changed, removed or added.
  * Change size - how much of the dictation was reworded overall.
"""

import re
from collections import Counter
from difflib import SequenceMatcher

# Above this share of reworded dictation, flag the letter for a careful read.
CHANGE_RATIO_WARNING = 0.30
MAX_WORD_CHANGES_LISTED = 60

_UNITS = {
    "zero": 0, "nought": 0, "oh": None, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000}

LATERALITY_TERMS = ("left", "right", "both", "bilateral", "bilaterally")
NEGATION_TERMS = ("no", "not", "nil", "without", "never", "none", "neither", "nor",
                  "cannot", "denies", "denied", "negative", "absent")

_STOPWORDS = set(
    "a an the and or but of to in on at for with by from as is are was were be been "
    "has have had it its this that these those he she his her him they them their "
    "we our i my you your so also then there which who "
    "am will would do does did 's".split()
)

_CONTRACTIONS = {"can't": ["can", "not"], "won't": ["will", "not"], "cannot": ["can", "not"],
                 "shan't": ["shall", "not"]}
_CONTRACTION_SUFFIXES = (("n't", "not"), ("'ve", "have"), ("'re", "are"), ("'ll", "will"),
                         ("'d", "would"), ("'m", "am"), ("'s", "'s"))

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")


def tokenize(text):
    """Lower-case word and number tokens, punctuation dropped. Splits "6/6",
    "14mmHg", "0.5%" into their number and word parts, and contractions into
    their parts ("isn't" -> "is not") so expanding them isn't a change."""
    tokens = []
    for t in (t.lower() for t in _TOKEN_RE.findall(text.replace("\u2019", "'"))):
        if t in _CONTRACTIONS:
            tokens.extend(_CONTRACTIONS[t])
            continue
        for suffix, expansion in _CONTRACTION_SUFFIXES:
            if t.endswith(suffix) and len(t) > len(suffix):
                tokens.extend([t[: -len(suffix)], expansion])
                break
        else:
            tokens.append(t)
    return tokens


def _number_words_to_digits(tokens):
    """Turns runs of number words into a single digit token, so "twenty five"
    and "25" compare equal. Other tokens pass through unchanged."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t in _UNITS and _UNITS[t] is not None or t in _TENS:
            value = _UNITS.get(t) if t in _UNITS else _TENS[t]
            j = i + 1
            if t in _TENS and j < len(tokens) and tokens[j] in _UNITS and _UNITS[tokens[j]] and _UNITS[tokens[j]] < 10:
                value += _UNITS[tokens[j]]
                j += 1
            if j < len(tokens) and tokens[j] in _SCALES:
                value *= _SCALES[tokens[j]]
                j += 1
            out.append(str(value))
            i = j
        else:
            out.append(t)
            i += 1
    return out


def normalised_tokens(text):
    return _number_words_to_digits(tokenize(text))


def _is_number(token):
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", token))


def _number_counts(tokens):
    # "1" on its own is too often "one of", "one eye" etc. to be useful noise-free,
    # but dropping it would hide real changes - so keep everything.
    return Counter(t.rstrip("0").rstrip(".") if "." in t else t for t in tokens if _is_number(t))


def _term_counts(text, terms):
    lower = text.lower()
    counts = Counter()
    for term in terms:
        counts[term] = len(re.findall(rf"\b{re.escape(term)}\b", lower))
    return counts


def _negation_counts(text):
    counts = _term_counts(text, NEGATION_TERMS)
    # "n't" contractions: "isn't" in the dictation and "is not" in the letter
    # are the same negation, so fold them into "not".
    counts["not"] += len(re.findall(r"n't\b", text.lower()))
    return counts


def _counter_differences(raw_counts, letter_counts):
    """Returns [(term, dictated_count, letter_count)] for terms that differ."""
    keys = sorted(set(raw_counts) | set(letter_counts), key=str)
    return [(k, raw_counts.get(k, 0), letter_counts.get(k, 0)) for k in keys
            if raw_counts.get(k, 0) != letter_counts.get(k, 0)]


def _contexts(text, term, width=60, limit=3):
    """Short snippets around each occurrence of `term`, for the report."""
    snippets = []
    pattern = rf"\b{re.escape(term)}\b" if not _is_number(term) else rf"(?<![\d.]){re.escape(term)}(?![\d])"
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        start, end = max(0, m.start() - width), min(len(text), m.end() + width)
        snippet = " ".join(text[start:end].split())
        snippets.append(("..." if start else "") + snippet + ("..." if end < len(text) else ""))
        if len(snippets) >= limit:
            break
    return snippets


def word_changes(raw_text, letter_text):
    """Word-level diff of dictation vs letter. Returns (changes, change_ratio)
    where changes is a list of (kind, dictated_words, letter_words)."""
    raw_tokens, letter_tokens = normalised_tokens(raw_text), normalised_tokens(letter_text)
    matcher = SequenceMatcher(None, raw_tokens, letter_tokens, autojunk=False)
    changes = []
    unchanged = 0
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            unchanged += i2 - i1
            continue
        removed, added = raw_tokens[i1:i2], letter_tokens[j1:j2]
        # Ignore pure tidying of little words ("the", "a", "and"...).
        if all(w in _STOPWORDS for w in removed + added):
            unchanged += i2 - i1
            continue
        kind = {"replace": "changed", "delete": "removed", "insert": "added"}[op]
        changes.append((kind, " ".join(removed), " ".join(added)))
    ratio = 1 - unchanged / len(raw_tokens) if raw_tokens else 0.0
    return changes, ratio


def load_vocabulary(path):
    """Reads vocabulary.txt: one term per line, '#' starts a comment."""
    terms = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                term = line.split("#", 1)[0].strip()
                if term:
                    terms.append(term)
    except FileNotFoundError:
        pass
    return terms


_SALUTATION_RE = re.compile(r"\b[Dd]ear\b")


def _from_salutation(text):
    """The text from "Dear ..." onwards, or all of it if there's no "Dear"."""
    m = _SALUTATION_RE.search(text)
    return text[m.start():] if m else text


def run_checks(raw_text, letter_text, vocabulary=()):
    raw_tokens, letter_tokens = normalised_tokens(raw_text), normalised_tokens(letter_text)
    changes, _ = word_changes(raw_text, letter_text)
    # Measure rewording from the salutation on, so removing dictated typist
    # instructions before "Dear ..." doesn't count as rewording.
    _, ratio = word_changes(_from_salutation(raw_text), _from_salutation(letter_text))

    vocab_raw = _term_counts(raw_text, [t.lower() for t in vocabulary])
    vocab_letter = _term_counts(letter_text, [t.lower() for t in vocabulary])
    vocab_issues = [(t, r, l) for t, r, l in _counter_differences(vocab_raw, vocab_letter) if (r == 0) != (l == 0)]

    return {
        "numbers": _counter_differences(_number_counts(raw_tokens), _number_counts(letter_tokens)),
        "laterality": _counter_differences(_term_counts(raw_text, LATERALITY_TERMS), _term_counts(letter_text, LATERALITY_TERMS)),
        "negations": _counter_differences(_negation_counts(raw_text), _negation_counts(letter_text)),
        "vocabulary": vocab_issues,
        "changes": changes,
        "change_ratio": ratio,
    }


def build_report(*, raw_text, letter_text, checks, metadata, letter_filename,
                 audio_filename, model_name, model_notes, edit_error, generated_at):
    """Returns the report as a string."""
    concerns = []
    if edit_error:
        concerns.append(f"The letter was NOT edited by the model ({edit_error}). "
                        "It is the raw transcript with basic formatting only.")
    if checks["numbers"]:
        concerns.append(f"{len(checks['numbers'])} number(s) differ between the dictation and the letter.")
    if checks["laterality"]:
        concerns.append("Left/right/bilateral mentions differ - check the correct eye is described.")
    if checks["negations"]:
        concerns.append("Negations (no/not/nil/without...) differ - a lost or added negative can reverse the meaning.")
    if checks["vocabulary"]:
        concerns.append(f"{len(checks['vocabulary'])} medical term(s) appear in only one of the dictation or the letter.")
    if checks["change_ratio"] > CHANGE_RATIO_WARNING:
        concerns.append(f"{checks['change_ratio']:.0%} of the dictation was reworded (threshold {CHANGE_RATIO_WARNING:.0%}).")
    if model_notes:
        concerns.append(f"The model flagged {len(model_notes)} change(s) it was unsure about.")

    lines = []
    add = lines.append
    rule = "=" * 72

    add(rule)
    add(f"REVIEW REPORT - {letter_filename}")
    add(rule)
    add(f"Generated:    {generated_at}")
    add(f"Audio:        {audio_filename} (in archive/)")
    add(f"Author:       {metadata.get('author_id') or '?'}    Work type: {metadata.get('work_type') or '?'}    Job: {metadata.get('job_number') or '?'}")
    add(f"Patient:      {metadata.get('patient_name') or '(not in XML)'}")
    add(f"Edited by:    {'(not edited)' if edit_error else model_name}")
    add("")
    if concerns:
        add("STATUS: REVIEW CAREFULLY")
        for c in concerns:
            add(f"  * {c}")
    else:
        add("STATUS: No automatic concerns found - a quick read is still required.")
    add("")
    add("Automated checks catch common editing errors; they cannot confirm the")
    add("letter is clinically correct. Read the letter before it is sent.")

    def section(title):
        add("")
        add("-" * 72)
        add(title)
        add("-" * 72)

    section("1. NUMBERS, MEASUREMENTS AND DOSES")
    if not checks["numbers"]:
        add("OK - every number in the dictation appears in the letter, none added.")
    for term, dictated, written in checks["numbers"]:
        add(f'  "{term}": dictated {dictated}x, in letter {written}x')
        for s in _contexts(raw_text, term):
            add(f"      dictation: {s}")
        for s in _contexts(letter_text, term):
            add(f"      letter:    {s}")
    if checks["numbers"]:
        add("  (Number words such as \"six\" are counted as digits. \"Six six\" -> \"6/6\" is fine.)")

    for number, title, key, ok_text in (
        ("2", "LEFT / RIGHT / BILATERAL", "laterality", "OK - left/right/both/bilateral mentions match."),
        ("3", "NEGATIONS (no, not, nil, without, denies...)", "negations", "OK - negations match."),
    ):
        section(f"{number}. {title}")
        if not checks[key]:
            add(ok_text)
        for term, dictated, written in checks[key]:
            add(f'  "{term}": dictated {dictated}x, in letter {written}x')
            for s in _contexts(raw_text, term):
                add(f"      dictation: {s}")
            for s in _contexts(letter_text, term):
                add(f"      letter:    {s}")

    section("4. MEDICAL TERMS (from vocabulary.txt)")
    if not checks["vocabulary"]:
        add("OK - no listed term was dropped or introduced.")
    for term, dictated, written in checks["vocabulary"]:
        where = "dropped from the letter" if written == 0 else "added in the letter (not dictated)"
        add(f'  "{term}": {where}')

    section("5. CHANGES THE MODEL WAS UNSURE ABOUT (its own notes)")
    if edit_error:
        add("n/a - the model did not edit this letter.")
    elif not model_notes:
        add("None reported.")
    for note in model_notes:
        add(f"  * {note}")

    section(f"6. ALL WORDING CHANGES ({checks['change_ratio']:.0%} of the dictation reworded)")
    add("Removed typist instructions (\"the letter goes to...\", \"new paragraph\") are")
    add("expected here. Look for changes to clinical content.")
    if not checks["changes"]:
        add("  No wording changes.")
    for kind, removed, added in checks["changes"][:MAX_WORD_CHANGES_LISTED]:
        if kind == "changed":
            add(f'  changed: "{removed}"  ->  "{added}"')
        elif kind == "removed":
            add(f'  removed: "{removed}"')
        else:
            add(f'  added:   "{added}"')
    if len(checks["changes"]) > MAX_WORD_CHANGES_LISTED:
        add(f"  ... and {len(checks['changes']) - MAX_WORD_CHANGES_LISTED} more.")

    section("7. RAW TRANSCRIPT (exactly as Whisper heard it)")
    add(raw_text.strip() or "(empty)")
    add("")
    return "\n".join(lines) + "\n"
