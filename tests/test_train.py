from sql_env import data
from sql_env import train as train_mod


def patch_offline(toy_db, monkeypatch):
    examples = [
        data.SpiderExample(db_id="toy", question="How many students?", query="SELECT COUNT(*) FROM students"),
        data.SpiderExample(db_id="toy", question="List names.", query="SELECT name FROM students ORDER BY id"),
    ]
    monkeypatch.setattr(data, "load_split", lambda split: examples)
    monkeypatch.setattr(data, "get_db_path", lambda db_id: toy_db)
    return examples


def test_build_dataset_has_expected_columns(toy_db, monkeypatch):
    patch_offline(toy_db, monkeypatch)
    ds = train_mod.build_dataset("train", num_examples=2)
    assert ds.column_names == ["prompt", "db_id", "gold_sql"]
    assert len(ds) == 2
    # chat-format prompt: system + user, schema baked into the user turn
    assert ds[0]["prompt"][0]["role"] == "system"
    assert "CREATE TABLE students" in ds[0]["prompt"][1]["content"]


def test_build_dataset_respects_num_examples(toy_db, monkeypatch):
    patch_offline(toy_db, monkeypatch)
    ds = train_mod.build_dataset("train", num_examples=1)
    assert len(ds) == 1


def test_extract_sql_strips_code_fence():
    assert train_mod._extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert train_mod._extract_sql("SELECT 1") == "SELECT 1"
    assert train_mod._extract_sql([{"role": "assistant", "content": "SELECT 1"}]) == "SELECT 1"


def test_sql_execution_reward_matches_env_reward(toy_db, monkeypatch):
    patch_offline(toy_db, monkeypatch)
    prompts = ["p1", "p2"]
    completions = ["SELECT COUNT(*) FROM students", "SELECT 999"]
    rewards = train_mod.sql_execution_reward(
        prompts=prompts,
        completions=completions,
        db_id=["toy", "toy"],
        gold_sql=["SELECT COUNT(*) FROM students", "SELECT COUNT(*) FROM students"],
    )
    assert rewards == [1.0, 0.0]


def test_sql_execution_reward_handles_conversational_completions(toy_db, monkeypatch):
    patch_offline(toy_db, monkeypatch)
    completions = [[{"role": "assistant", "content": "```sql\nSELECT COUNT(*) FROM students\n```"}]]
    rewards = train_mod.sql_execution_reward(
        prompts=["p1"],
        completions=completions,
        db_id=["toy"],
        gold_sql=["SELECT COUNT(*) FROM students"],
    )
    assert rewards == [1.0]
