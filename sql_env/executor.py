"""Sandboxed SQLite execution for untrusted, model-generated SQL.

Safety measures:
  - opened with ``mode=ro`` (OS-level read-only) plus ``PRAGMA query_only``,
    so no write/DDL statement can modify the database file.
  - a progress handler aborts the query once it runs past a wall-clock
    timeout (works cross-platform, unlike SIGALRM, so it also runs on Windows).
  - results are capped at ``max_rows`` so a huge result set can't blow up
    memory or dominate reward computation.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MAX_ROWS = 10_000


@dataclass
class ExecutionResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    truncated: bool = False
    elapsed_s: float = 0.0


def execute_query(
    db_path: str | Path,
    sql: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ExecutionResult:
    """Run one SQL statement read-only against ``db_path`` and return its result.

    Never raises: SQL errors, timeouts, and attempted writes are all reported
    through ``ExecutionResult.error`` instead, since model output is
    untrusted and callers (the env's reward function) need a result object
    either way.
    """
    start = time.monotonic()
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_s)
    except sqlite3.Error as e:
        return ExecutionResult(ok=False, error=f"could not open database: {e}")

    try:
        conn.execute("PRAGMA query_only = ON;")

        def _abort_if_over_time() -> int:
            return 1 if (time.monotonic() - start) > timeout_s else 0

        conn.set_progress_handler(_abort_if_over_time, 1000)

        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []

        rows: list[tuple] = []
        truncated = False
        for row in cur:
            if len(rows) >= max_rows:
                truncated = True
                break
            rows.append(row)

        return ExecutionResult(
            ok=True,
            rows=rows,
            columns=columns,
            truncated=truncated,
            elapsed_s=time.monotonic() - start,
        )
    except sqlite3.OperationalError as e:
        elapsed = time.monotonic() - start
        if elapsed > timeout_s:
            return ExecutionResult(ok=False, error="query timed out", elapsed_s=elapsed)
        return ExecutionResult(ok=False, error=str(e), elapsed_s=elapsed)
    except sqlite3.Error as e:
        return ExecutionResult(ok=False, error=str(e), elapsed_s=time.monotonic() - start)
    finally:
        conn.close()
