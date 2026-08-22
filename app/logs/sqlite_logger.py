"""
SQLiteExecutionLogger: the (only, for now) ExecutionLogger implementation.

Schema (created on first use if missing):
  agent_runs       (run_id, session_id, timestamp, user_request, selected_model,
                     task_category, status, iteration_count, duration_seconds,
                     tool_call_count, errors)
  tool_executions  (id, run_id, tool_name, arguments, success, duration_seconds,
                     output_size, error, timestamp)

`errors` and `arguments` are stored as JSON text -- simple columns, no
extra tables, per the "keep schema simple" instruction. Tool `arguments`
are the user/model-supplied call arguments (needed for audit); tool
*output* is deliberately not stored here, only its size -- see
docs/security.md.

`tool_executions.run_id` is deliberately NOT a foreign key to
`agent_runs.run_id`. Agent logs each tool call as it happens, mid-run,
and only writes the parent `agent_runs` row once the whole run finishes
-- so a tool_executions row routinely exists before its parent row does,
and would still exist with no parent at all if the process crashed
before the run completed. That's the point: partial-run auditability.
A strict FK here would reject exactly the writes this design relies on.

Every write method rolls back on failure before re-raising. Without
that, a failed statement leaves its transaction open, which then blocks
writes from *any other connection to the same file* -- including a
different SQLiteMemoryStore/SQLiteExecutionLogger instance pointed at
the same database -- until the dangling connection is closed. This was
found live (an FK violation cascaded into "database is locked" on an
unrelated connection for the rest of the process) and is exactly the
failure mode this rollback exists to prevent.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from app.logs.base import AgentRunRecord, ExecutionLogger, ToolExecutionLogRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    session_id TEXT,
    timestamp TEXT NOT NULL,
    user_request TEXT NOT NULL,
    selected_model TEXT,
    task_category TEXT,
    status TEXT NOT NULL,
    iteration_count INTEGER NOT NULL,
    duration_seconds REAL NOT NULL,
    tool_call_count INTEGER NOT NULL,
    errors TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_session_id ON agent_runs(session_id);

CREATE TABLE IF NOT EXISTS tool_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments TEXT NOT NULL,
    success INTEGER NOT NULL,
    duration_seconds REAL NOT NULL,
    output_size INTEGER NOT NULL,
    error TEXT,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tool_executions_run_id ON tool_executions(run_id);
"""


class SQLiteExecutionLogger(ExecutionLogger):
    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        # See the matching comment in app/memory/sqlite_store.py.
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def log_tool_execution(self, record: ToolExecutionLogRecord) -> None:
        try:
            self._conn.execute(
                "INSERT INTO tool_executions "
                "(run_id, tool_name, arguments, success, duration_seconds, output_size, error, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.run_id,
                    record.tool_name,
                    json.dumps(record.arguments, default=str),
                    1 if record.success else 0,
                    record.duration_seconds,
                    record.output_size,
                    record.error,
                    record.timestamp,
                ),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def log_run(self, record: AgentRunRecord) -> None:
        try:
            self._conn.execute(
                "INSERT INTO agent_runs "
                "(run_id, session_id, timestamp, user_request, selected_model, task_category, "
                " status, iteration_count, duration_seconds, tool_call_count, errors) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.run_id,
                    record.session_id,
                    record.timestamp,
                    record.user_request,
                    record.selected_model,
                    record.task_category,
                    record.status,
                    record.iteration_count,
                    record.duration_seconds,
                    record.tool_call_count,
                    json.dumps(record.errors),
                ),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
