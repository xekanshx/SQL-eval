# sql-env

A Gymnasium-style RL environment for text-to-SQL, benchmarked on
[Spider](https://yale-lily.github.io/spider).

## Why this exists

Reward here is *verifiable*: run the model's SQL, run the gold SQL, compare
the result sets. No learned reward model, no human judgment — just
execution. That makes it a clean target for RL (or just for benchmarking a
model/prompt).

## How it works

```python
from sql_env import SQLEnv

env = SQLEnv(split="validation")       # Spider's dev set
obs, info = env.reset(task_idx=0)      # obs = schema + question (text)
print(obs)

sql = "SELECT count(*) FROM singer"    # <- a policy (human, LLM, RL agent) produces this
obs, reward, terminated, truncated, info = env.step(sql)
print(reward, info["reason"])          # 1.0 "match" / 0.0 "mismatch" or "execution_error"
```

- One episode = one question. `step` always ends the episode
  (`terminated=True`) — this is Spider's single-shot setting, not multi-turn.
- `reward.py` compares result rows as a multiset (order-insensitive) unless
  the gold query has an `ORDER BY`, matching how Spider/BIRD score execution
  accuracy.
- `executor.py` runs SQL against a read-only SQLite connection with a
  wall-clock timeout and a row cap, since the SQL being executed is
  model-generated and untrusted.
- `data.py` downloads Spider's questions (`xlangai/spider` on HF) and the
  per-question SQLite databases (`prem-research/spider` on HF) on first use,
  caching databases under `data/databases/`.

## Setup

```
pip install -r requirements.txt
```

First run needs network access to pull Spider's dataset and DB files from
Hugging Face Hub (cached afterwards).

## Running the benchmark

```
python -m sql_env.benchmark --policy gold --num-tasks 10   # sanity check: should be 100%
python -m sql_env.benchmark --policy empty --num-tasks 10  # sanity check: should be ~0%
python -m sql_env.benchmark --policy claude --num-tasks 20 # needs ANTHROPIC_API_KEY
```

Or from code, to compare policies on the exact same tasks:

```python
from sql_env.benchmark import run_benchmark, make_claude_policy
from sql_env.env import SQLEnv

env = SQLEnv(split="validation")
result = run_benchmark(make_claude_policy(model="claude-sonnet-5-5"), env=env, num_tasks=50)
print(result.summary())
for ep in result.episodes:
    if ep.reward == 0.0:
        print(ep.task_idx, ep.db_id, ep.reason, ep.pred_error)
```

## Specializing on your own data

Spider trains/evaluates for *generalization* across many schemas. If instead
you want a model that answers questions about *one specific database* well
(the way you'd actually deploy this), use the synthetic source:

```
python -m sql_env.train --source synthetic --num-examples 300 --max-steps 150
python -m sql_env.benchmark --source synthetic --policy local --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter checkpoints/grpo-sql
```

[sql_env/synthetic.py](sql_env/synthetic.py) builds a small toy-shop SQLite
DB (customers, employees, products, orders, order_items) and generates
~300 train / 60 validation (question, gold SQL) pairs from templates
grounded in that DB's actual data -- counts, filters, joins, group-bys,
aggregates, top-N. Every `SQLEnv`, `benchmark.py`, and `train.py` entry
point that takes Spider also takes this via `source=sql_env.synthetic` (or
`--source synthetic` on the CLI) since it implements the same
`load_split`/`get_db_path` interface as `sql_env.data`.

To point this at *your own* real database instead of the toy one: swap in
your own `load_split`/`get_db_path` (even a hardcoded list of
question/SQL pairs plus a path to your `.sqlite` file is enough), and
everything else -- reward, training, benchmarking -- works unchanged.

### Results from one training run

`Qwen2.5-Coder-1.5B-Instruct` + LoRA, 150 GRPO steps, 300 synthetic
examples, ~7 minutes on an RTX 5060 Ti:

| | execution accuracy on the 60-example validation set |
|---|---|
| base model (no training) | 93.3% |
| after GRPO training | 96.7% |

Code-tuned models are already fairly good at basic SQL, so the base model
isn't starting from zero -- there's a ceiling effect, not a 50-point jump
to expect. Also note train/validation here are different random draws
from the *same* template pool (documented in `synthetic.py`), so this
measures "did it get better on this DB's question patterns," not provable
generalization to arbitrary phrasing. That said, spot-checking with
phrasings that don't match any training template (e.g. "Which city has
the most customers?") still produced correct SQL -- see `ask.py` below.

### Ask it questions

```
python -m sql_env.ask --adapter checkpoints/grpo-shop
```

```
> How many customers are there?
SQL:  SELECT count(*) FROM customers
  count(*)
  18

> Which city has the most customers?
SQL:  SELECT city FROM customers GROUP BY city ORDER BY COUNT(*) DESC LIMIT 1
  city
  Seattle
```

Omit `--adapter` to talk to the base (untrained) model instead, for comparison.

### Or a web UI

```
python -m sql_env.server --adapter checkpoints/grpo-shop
```

Then open **http://127.0.0.1:8000**. [sql_env/server.py](sql_env/server.py)
is a small FastAPI app that loads the model once and serves
[web/index.html](web/index.html) (plain HTML/JS, no build step) plus one
JSON endpoint (`POST /api/ask`). It's meant as a quick local UI to try the
model, not a deployment -- no auth, single in-process model, same scope as
`ask.py`. Omit `--adapter` to try the base model instead.

## Training

`sql_env/benchmark.py` only *evaluates* policies — including the Claude
baseline, since you can't backprop through a closed-weight API. To actually
train, `sql_env/train.py` fine-tunes an open-weight model with
[GRPO](https://huggingface.co/papers/2402.03300) (via `trl.GRPOTrainer`),
using the exact same `compute_reward` the env/benchmark use as the RL
signal — so training progress and benchmark accuracy are directly
comparable.

```
python -m sql_env.train --num-examples 200 --max-steps 60
```

Defaults to `Qwen/Qwen2.5-Coder-1.5B-Instruct` with LoRA (`--no-lora` for a
full fine-tune, if you have the VRAM). Needs a GPU; verified working on an
RTX 5060 Ti (16GB) with a smaller model (`Qwen2.5-Coder-0.5B-Instruct`) as a
smoke test. Checkpoints land in `checkpoints/<run>/` (gitignored). After
training, point `benchmark.py` at the saved checkpoint path instead of a
base model name to see the accuracy change.

## Tests

```
pytest
```

All tests run offline against a tiny in-memory-style SQLite fixture (no
Spider download needed) — they check the executor's sandboxing (blocked
writes/DDL, timeouts, row caps), the reward function's matching rules, and
the full `reset()`/`step()` episode loop.

## Scope / what's not here yet

This is single-turn, Spider-only, execution-accuracy-only. Natural next
steps if the task grows:
- **Multi-turn**: let the policy inspect the schema, run exploratory
  queries, and submit a final answer across several `step()` calls, instead
  of one shot.
- **BIRD**: a harder benchmark (noisier schemas, requires external
  knowledge hints). Would need a second loader in `data.py`.
- **Partial credit / efficiency reward**: Spider/BIRD's "Valid Efficiency
  Score" penalizes correct-but-slow queries — `executor.py` already reports
  `elapsed_s`, so this is a small step from here.
