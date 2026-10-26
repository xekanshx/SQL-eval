from sql_env import data
from sql_env.benchmark import empty_policy, make_gold_cheating_policy, run_benchmark
from sql_env.env import SQLEnv


def make_offline_env(toy_db, monkeypatch):
    examples = [
        data.SpiderExample(db_id="toy", question="How many students?", query="SELECT COUNT(*) FROM students"),
        data.SpiderExample(db_id="toy", question="List names.", query="SELECT name FROM students ORDER BY id"),
        data.SpiderExample(db_id="toy", question="Oldest student age.", query="SELECT MAX(age) FROM students"),
    ]
    monkeypatch.setattr(data, "load_split", lambda split: examples)
    monkeypatch.setattr(data, "get_db_path", lambda db_id: toy_db)
    return SQLEnv(split="validation")


def test_gold_policy_gets_perfect_accuracy(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    result = run_benchmark(make_gold_cheating_policy(env), env=env)
    assert result.n == 3
    assert result.accuracy == 1.0
    assert result.error_rate == 0.0


def test_empty_policy_gets_zero_accuracy(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    result = run_benchmark(empty_policy, env=env)
    assert result.accuracy == 0.0
    assert result.error_rate == 0.0  # empty query runs fine, it just returns no rows
    assert all(e.reason == "mismatch" for e in result.episodes)


def test_num_tasks_limits_run(toy_db, monkeypatch):
    env = make_offline_env(toy_db, monkeypatch)
    result = run_benchmark(empty_policy, env=env, num_tasks=2)
    assert result.n == 2
