from sql_env.executor import execute_query


def test_select_returns_rows(toy_db):
    result = execute_query(toy_db, "SELECT name, age FROM students ORDER BY id")
    assert result.ok
    assert result.columns == ["name", "age"]
    assert result.rows == [("Alice", 20), ("Bob", 22), ("Cara", 21)]


def test_syntax_error_is_reported_not_raised(toy_db):
    result = execute_query(toy_db, "SELEKT * FROM students")
    assert not result.ok
    assert result.error is not None


def test_unknown_table_is_reported(toy_db):
    result = execute_query(toy_db, "SELECT * FROM nonexistent")
    assert not result.ok


def test_writes_are_blocked(toy_db):
    result = execute_query(toy_db, "INSERT INTO students (id, name, age) VALUES (4, 'Dan', 19)")
    assert not result.ok

    # Confirm the write genuinely didn't happen.
    check = execute_query(toy_db, "SELECT COUNT(*) FROM students")
    assert check.rows == [(3,)]


def test_ddl_is_blocked(toy_db):
    result = execute_query(toy_db, "DROP TABLE students")
    assert not result.ok

    check = execute_query(toy_db, "SELECT COUNT(*) FROM students")
    assert check.ok


def test_row_cap_truncates(toy_db):
    result = execute_query(toy_db, "SELECT * FROM students", max_rows=2)
    assert result.ok
    assert result.truncated
    assert len(result.rows) == 2


def test_runaway_query_times_out(toy_db):
    runaway = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
        "SELECT COUNT(*) FROM cnt"
    )
    result = execute_query(toy_db, runaway, timeout_s=0.2)
    assert not result.ok
    assert "timed out" in result.error
