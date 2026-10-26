from sql_env import data
from sql_env.env import SQLEnv


def make_offline_env(toy_db, monkeypatch):
    """A SQLEnv wired to the local toy_db fixture instead of real Spider,
    so these tests run with no network access.
    """
    examples = [
        data.SpiderExample(db_id="toy", question="How many students are there?", query="SELECT COUNT(*) FROM students"),
        data.SpiderExample(db_id="toy", question="List student names.", query="SELECT name FROM students ORDER BY id"),
    ]
    monkeypatch.setattr(data, "load_split", lambda split: examples)
    monkeypatch.setattr(data, "get_db_path", lambda db_id: toy_db)
    return SQLEnv(split="validation")


def test_reset_returns_schema_and_question(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    obs, info = env.reset(task_idx=0)
    assert "CREATE TABLE students" in obs
    assert "How many students are there?" in obs
    assert info["db_id"] == "toy"


def test_step_with_correct_sql_scores_one(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    env.reset(task_idx=0)
    obs, reward, terminated, truncated, info = env.step("SELECT COUNT(*) FROM students")
    assert reward == 1.0
    assert terminated is True
    assert truncated is False


def test_step_with_wrong_sql_scores_zero(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    env.reset(task_idx=0)
    _, reward, _, _, info = env.step("SELECT COUNT(*) FROM students WHERE age > 100")
    assert reward == 0.0


def test_step_with_invalid_sql_reports_execution_error(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    env.reset(task_idx=0)
    _, reward, _, _, info = env.step("NOT VALID SQL")
    assert reward == 0.0
    assert info["reason"] == "execution_error"
    assert info["pred_error"] is not None


def test_requires_reset_before_step(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    try:
        env.step("SELECT 1")
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
