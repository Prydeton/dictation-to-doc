"""Local SQLite store tracking which Olympus dictations have been processed.

Keyed by the XML <guid> (falling back to filename + wav size + created_date if
a sidecar XML ever lacks a <guid>), so read-only shadow mode never processes
the same dictation twice even though the original files stay untouched in
Olympus's folders.
"""

import os
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

MELBOURNE_TZ = ZoneInfo("Australia/Melbourne")
MAX_ATTEMPTS = 3


def dictation_key(metadata, wav_path):
    """Returns a stable unique key for a recording.

    Prefers (author_id, created_date, wav_size) over XML <guid>, because
    Olympus DSS Player Pro can regenerate <guid> when it rewrites/rebuilds
    a .wav.xml file for the same recording. Falls back to <guid> if
    created_date is missing.
    """
    try:
        size = os.path.getsize(wav_path)
    except OSError:
        size = 0
    created = (metadata.get("created_date") or "").strip()
    author = (metadata.get("author_id") or "").strip().upper()
    if created and size > 0:
        return f"rec:{author}:{created}:{size}"
    guid = (metadata.get("guid") or "").strip()
    if guid:
        return guid.upper()
    return f"fallback:{os.path.basename(wav_path)}:{size}:{created}"


def legacy_guid_key(metadata):
    """Returns the uppercase XML <guid> if present (for backwards compatibility
    with existing state.db rows keyed by GUID)."""
    guid = (metadata.get("guid") or "").strip()
    return guid.upper() if guid else None


class StateStore:
    def __init__(self, db_path):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dictations (
                    dictation_key TEXT PRIMARY KEY,
                    source_path   TEXT NOT NULL,
                    author_id     TEXT,
                    job_number    TEXT,
                    status        TEXT NOT NULL,
                    output_file   TEXT,
                    attempts      INTEGER NOT NULL DEFAULT 0,
                    last_error    TEXT,
                    updated_at    TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transcriptions (
                    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                    dictation_key      TEXT NOT NULL,
                    source_wav_path    TEXT NOT NULL,
                    source_xml_path    TEXT NOT NULL,
                    source_filename    TEXT NOT NULL,
                    author_id          TEXT,
                    work_type          TEXT,
                    job_number         TEXT,
                    output_letter_path TEXT NOT NULL,
                    output_report_path TEXT NOT NULL,
                    output_filename    TEXT NOT NULL,
                    review_status      TEXT,
                    stt_model          TEXT,
                    editor_model       TEXT,
                    stt_seconds        REAL,
                    editor_seconds     REAL,
                    transcribed_at     TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _now():
        return datetime.now(MELBOURNE_TZ).isoformat(timespec="seconds")

    def should_skip(self, key, max_attempts=MAX_ATTEMPTS):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status, attempts FROM dictations WHERE dictation_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return False
        if row["status"] in ("completed", "seeded"):
            return True
        if row["status"] == "failed" and row["attempts"] >= max_attempts:
            return True
        return False

    def mark_completed(self, key, source_path, author_id, job_number, output_file):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dictations (
                    dictation_key, source_path, author_id, job_number,
                    status, output_file, attempts, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, 'completed', ?, 1, NULL, ?)
                ON CONFLICT(dictation_key) DO UPDATE SET
                    source_path = excluded.source_path,
                    author_id   = excluded.author_id,
                    job_number  = excluded.job_number,
                    status      = 'completed',
                    output_file = excluded.output_file,
                    attempts    = dictations.attempts + 1,
                    last_error  = NULL,
                    updated_at  = excluded.updated_at
                """,
                (key, source_path, author_id, job_number, output_file, self._now()),
            )

    def mark_seeded(self, key, source_path, author_id, job_number):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO dictations (
                    dictation_key, source_path, author_id, job_number,
                    status, output_file, attempts, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, 'seeded', NULL, 0, NULL, ?)
                """,
                (key, source_path, author_id, job_number, self._now()),
            )

    def record_failure(self, key, source_path, author_id, job_number, error_message):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dictations (
                    dictation_key, source_path, author_id, job_number,
                    status, output_file, attempts, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, 'failed', NULL, 1, ?, ?)
                ON CONFLICT(dictation_key) DO UPDATE SET
                    source_path = excluded.source_path,
                    status      = 'failed',
                    attempts    = dictations.attempts + 1,
                    last_error  = excluded.last_error,
                    updated_at  = excluded.updated_at
                """,
                (key, source_path, author_id, job_number, str(error_message)[:500], self._now()),
            )
            row = conn.execute(
                "SELECT attempts FROM dictations WHERE dictation_key = ?",
                (key,),
            ).fetchone()
            return row["attempts"] if row else 1

    def record_transcription(
        self,
        *,
        key,
        source_wav_path,
        source_xml_path,
        author_id,
        work_type,
        job_number,
        output_letter_path,
        output_report_path,
        review_status,
        stt_model,
        editor_model,
        stt_seconds,
        editor_seconds,
    ):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO transcriptions (
                    dictation_key, source_wav_path, source_xml_path, source_filename,
                    author_id, work_type, job_number,
                    output_letter_path, output_report_path, output_filename,
                    review_status, stt_model, editor_model,
                    stt_seconds, editor_seconds, transcribed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    source_wav_path,
                    source_xml_path,
                    os.path.basename(source_wav_path),
                    author_id,
                    work_type,
                    job_number,
                    output_letter_path,
                    output_report_path,
                    os.path.basename(output_letter_path),
                    review_status,
                    stt_model,
                    editor_model,
                    round(stt_seconds, 2) if stt_seconds is not None else None,
                    round(editor_seconds, 2) if editor_seconds is not None else None,
                    self._now(),
                ),
            )

    def recent_transcriptions(self, limit=20):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM transcriptions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM dictations GROUP BY status"
            ).fetchall()
        return {row["status"]: row["n"] for row in rows}
