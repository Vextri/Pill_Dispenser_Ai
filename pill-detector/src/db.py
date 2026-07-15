"""
db.py
=====
Optional SQLite prediction logger.

Each inference result that the system classifies can be persisted with:
    timestamp        ISO-8601 UTC string
    predicted_class  the label string (or "unknown / flagged for review")
    confidence       top-1 softmax probability, 0.0 – 1.0
    pass_fail        "PASS" or "FAIL"

Pass/Fail semantics
-------------------
    PASS — the model identified a known pill with confidence ≥ threshold.
           In a real dispenser this means "proceed with dispensing".
    FAIL — confidence was below the threshold, or the predicted class is
           "unknown".  In a real dispenser this means "hold and alert".

Disabling logging
-----------------
Set  ENABLE_LOGGING = False  in config.py, or pass  --no-log  on the CLI
when running either inference script.  All calls to log_prediction() then
become no-ops — no import errors, no exceptions.

USAGE (from Python)
-------------------
    from src.db import setup_database, log_prediction, get_recent_predictions

    setup_database("predictions.db")           # safe to call every startup
    log_prediction("predictions.db", "round_white", 0.91, "PASS")
    rows = get_recent_predictions("predictions.db", limit=10)
    stats = get_prediction_stats("predictions.db")
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator, List, Tuple


# ===========================================================================
# Schema
# ===========================================================================

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    predicted_class TEXT    NOT NULL,
    confidence      REAL    NOT NULL CHECK(confidence BETWEEN 0.0 AND 1.0),
    pass_fail       TEXT    NOT NULL CHECK(pass_fail IN ('PASS', 'FAIL'))
);
"""

_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_predictions_timestamp
ON predictions (timestamp DESC);
"""


# ===========================================================================
# Internal connection helper
# ===========================================================================

@contextmanager
def _connect(db_path: str) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager that opens a SQLite connection, commits on clean exit,
    and rolls back + re-raises on any exception.

    Using a context manager here (instead of passing a shared connection)
    keeps every public function self-contained and thread-safe — each call
    gets its own short-lived connection.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row  # access columns by name as well as index
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ===========================================================================
# Public API
# ===========================================================================

def setup_database(db_path: str) -> None:
    """
    Create the predictions table and timestamp index if they do not exist.
    Safe to call on every startup — uses CREATE IF NOT EXISTS throughout.
    """
    with _connect(db_path) as conn:
        conn.execute(_CREATE_TABLE)
        conn.execute(_CREATE_INDEX)


def log_prediction(
    db_path: str,
    predicted_class: str,
    confidence: float,
    pass_fail: str,
) -> None:
    """
    Insert one prediction record into the database.

    Parameters
    ----------
    db_path         : Path to the SQLite file (created automatically if absent).
    predicted_class : Label string from the classifier.
    confidence      : Top-1 softmax probability in [0.0, 1.0].
    pass_fail       : Must be exactly "PASS" or "FAIL".

    Raises
    ------
    ValueError  if pass_fail is not "PASS" or "FAIL".
    sqlite3.Error if the write fails (e.g. disk full).
    """
    if pass_fail not in ("PASS", "FAIL"):
        raise ValueError(
            f"pass_fail must be 'PASS' or 'FAIL', got: {pass_fail!r}"
        )

    timestamp = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO predictions "
            "(timestamp, predicted_class, confidence, pass_fail) "
            "VALUES (?, ?, ?, ?)",
            (timestamp, predicted_class, float(confidence), pass_fail),
        )


def get_recent_predictions(
    db_path: str,
    limit: int = 10,
) -> List[Tuple]:
    """
    Retrieve the most recent prediction records, newest first.

    Returns a list of tuples:
        (id, timestamp, predicted_class, confidence, pass_fail)
    Returns an empty list if the database does not exist yet.
    """
    if not _db_exists(db_path):
        return []

    with _connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT id, timestamp, predicted_class, confidence, pass_fail "
            "FROM predictions "
            "ORDER BY id DESC "
            "LIMIT ?",
            (limit,),
        )
        return [tuple(row) for row in cursor.fetchall()]


def get_prediction_stats(db_path: str) -> dict:
    """
    Return aggregate statistics over all logged predictions.

    Returns
    -------
    dict with keys:
        total           int   — total number of logged predictions
        pass_count      int   — predictions that were PASS
        fail_count      int   — predictions that were FAIL
        avg_confidence  float — mean confidence over all predictions
    """
    if not _db_exists(db_path):
        return {"total": 0, "pass_count": 0, "fail_count": 0, "avg_confidence": 0.0}

    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*)                           AS total,
                SUM(CASE WHEN pass_fail = 'PASS'
                         THEN 1 ELSE 0 END)        AS pass_count,
                SUM(CASE WHEN pass_fail = 'FAIL'
                         THEN 1 ELSE 0 END)        AS fail_count,
                AVG(confidence)                    AS avg_confidence
            FROM predictions
            """
        ).fetchone()

    return {
        "total":          int(row["total"] or 0),
        "pass_count":     int(row["pass_count"] or 0),
        "fail_count":     int(row["fail_count"] or 0),
        "avg_confidence": round(float(row["avg_confidence"] or 0.0), 4),
    }


def clear_predictions(db_path: str) -> int:
    """
    Delete all rows from the predictions table.

    Returns the number of rows deleted.
    This operation cannot be undone — use with caution.
    """
    if not _db_exists(db_path):
        return 0

    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM predictions")
        return cursor.rowcount


# ===========================================================================
# Internal helper
# ===========================================================================

def _db_exists(db_path: str) -> bool:
    """Return True if the database file exists on disk."""
    return bool(db_path) and __import__("os").path.isfile(db_path)
