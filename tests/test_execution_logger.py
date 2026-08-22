import sqlite3

import pytest

from app.logs.base import AgentRunRecord, ToolExecutionLogRecord
from app.logs.sqlite_logger import SQLiteExecutionLogger


@pytest.fixture
def logger_and_db(tmp_path):
    db_path = tmp_path / "logs.db"
    logger = SQLiteExecutionLogger(db_path)
    yield logger, db_path
    logger.close()


def test_agent_run_persisted(logger_and_db):
    logger, db_path = logger_and_db
    record = AgentRunRecord(
        run_id="run-1",
        session_id="session-1",
        timestamp="2026-01-01T00:00:00",
        user_request="What is 12 * 7?",
        selected_model="qwen2.5:3b-instruct",
        task_category="general",
        status="success",
        iteration_count=1,
        duration_seconds=1.23,
        tool_call_count=0,
        errors=[],
    )

    logger.log_run(record)

    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT run_id, status, iteration_count FROM agent_runs WHERE run_id = ?", ("run-1",)).fetchone()
    conn.close()

    assert row == ("run-1", "success", 1)


def test_tool_execution_persisted(logger_and_db):
    logger, db_path = logger_and_db
    logger.log_run(
        AgentRunRecord(
            run_id="run-2", session_id=None, timestamp="2026-01-01T00:00:00", user_request="calc",
            selected_model="m", task_category="general", status="success", iteration_count=2,
            duration_seconds=2.0, tool_call_count=1, errors=[],
        )
    )
    record = ToolExecutionLogRecord(
        run_id="run-2",
        tool_name="python_analysis",
        arguments={"expression": "823 * 47"},
        success=True,
        duration_seconds=0.001,
        output_size=5,
        error=None,
        timestamp="2026-01-01T00:00:01",
    )

    logger.log_tool_execution(record)

    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT run_id, tool_name, success, output_size FROM tool_executions WHERE run_id = ?", ("run-2",)
    ).fetchone()
    conn.close()

    assert row == ("run-2", "python_analysis", 1, 5)


def test_failed_run_persisted_with_errors(logger_and_db):
    logger, db_path = logger_and_db
    record = AgentRunRecord(
        run_id="run-3", session_id="session-1", timestamp="2026-01-01T00:00:00",
        user_request="do something", selected_model="m", task_category="general",
        status="error", iteration_count=1, duration_seconds=0.5, tool_call_count=0,
        errors=["provider connection refused"],
    )

    logger.log_run(record)

    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT status, errors FROM agent_runs WHERE run_id = ?", ("run-3",)).fetchone()
    conn.close()

    assert row[0] == "error"
    assert "connection refused" in row[1]


def test_failed_write_does_not_block_subsequent_writes(logger_and_db):
    logger, db_path = logger_and_db
    record = AgentRunRecord(
        run_id="dup-run", session_id=None, timestamp="2026-01-01T00:00:00", user_request="x",
        selected_model="m", task_category="general", status="success", iteration_count=1,
        duration_seconds=0.1, tool_call_count=0, errors=[],
    )
    logger.log_run(record)

    # Same run_id again violates the agent_runs PRIMARY KEY -- must raise.
    with pytest.raises(Exception):
        logger.log_run(record)

    # A dangling open transaction from the failed insert above would make
    # this next write fail with "database is locked". It must succeed.
    logger.log_tool_execution(
        ToolExecutionLogRecord(
            run_id="dup-run", tool_name="python_analysis", arguments={}, success=True,
            duration_seconds=0.01, output_size=2, error=None, timestamp="2026-01-01T00:00:01",
        )
    )

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM tool_executions WHERE run_id = 'dup-run'").fetchone()[0]
    conn.close()
    assert count == 1


def test_tool_execution_can_be_logged_before_its_run_row_exists(logger_and_db):
    # Deliberate: Agent logs tool calls mid-run, before the parent
    # agent_runs row is written at the end. No FK should block this.
    logger, db_path = logger_and_db

    logger.log_tool_execution(
        ToolExecutionLogRecord(
            run_id="not-yet-written", tool_name="file_tool", arguments={"path": "x.csv"},
            success=True, duration_seconds=0.01, output_size=10, error=None,
            timestamp="2026-01-01T00:00:00",
        )
    )

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM tool_executions WHERE run_id = 'not-yet-written'").fetchone()[0]
    conn.close()
    assert count == 1


def test_duration_and_status_recorded(logger_and_db):
    logger, db_path = logger_and_db
    logger.log_run(
        AgentRunRecord(
            run_id="run-4", session_id=None, timestamp="2026-01-01T00:00:00", user_request="x",
            selected_model="m", task_category="general", status="max_iterations_reached",
            iteration_count=5, duration_seconds=9.87, tool_call_count=3, errors=["hit cap"],
        )
    )

    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT status, duration_seconds, tool_call_count FROM agent_runs WHERE run_id = ?", ("run-4",)
    ).fetchone()
    conn.close()

    assert row == ("max_iterations_reached", 9.87, 3)
