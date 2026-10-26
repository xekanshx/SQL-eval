from sql_env import synthetic as syn
from sql_env.executor import execute_query


def test_build_db_is_idempotent(tmp_path):
    path = tmp_path / "shop.sqlite"
    p1 = syn.build_db(path=path)
    mtime1 = p1.stat().st_mtime
    p2 = syn.build_db(path=path)  # second call should skip rebuilding
    assert p2.stat().st_mtime == mtime1


def test_get_db_path_rejects_unknown_db_id():
    try:
        syn.get_db_path("not_the_shop")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_every_generated_gold_query_executes():
    # Uses the shared data/synthetic/shop.sqlite cache (built once, reused);
    # build_db() is idempotent so this doesn't regenerate it.
    db_path = str(syn.build_db())
    train = syn.generate_examples(n=300, seed=0)
    val = syn.generate_examples(n=60, seed=1)

    failures = []
    for ex in train + val:
        result = execute_query(db_path, ex.query)
        if not result.ok:
            failures.append((ex.question, ex.query, result.error))

    assert failures == [], f"{len(failures)} gold queries failed to execute: {failures[:3]}"


def test_load_split_sizes_and_validation():
    syn.build_db()  # use the real cached DB for this one
    train = syn.load_split("train")
    val = syn.load_split("validation")
    assert len(train) == 300
    assert len(val) == 60

    try:
        syn.load_split("test")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_source_interface_matches_spider_data_module():
    # SQLEnv/train.py only need load_split(split) and get_db_path(db_id).
    assert callable(syn.load_split)
    assert callable(syn.get_db_path)
