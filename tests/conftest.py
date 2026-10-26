import sqlite3

import pytest


@pytest.fixture
def toy_db(tmp_path):
    """A tiny SQLite DB (one table, a few rows) for executor/env tests."""
    db_path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)")
    conn.executemany(
        "INSERT INTO students (id, name, age) VALUES (?, ?, ?)",
        [(1, "Alice", 20), (2, "Bob", 22), (3, "Cara", 21)],
    )
    conn.commit()
    conn.close()
    return str(db_path)
