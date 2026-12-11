# sql-env: an RL environment and eval suite for text-to-SQL

An RL environment with a **verifiable reward** for text-to-SQL (the reward runs the model's SQL and compares
result sets), GRPO training against that reward, and an **evaluation harness** built to answer
*"did RL actually help, and where?"* with paired significance tests, held-out data, failure
taxonomies and pass@k.

Everything below was run on one consumer GPU (RTX 5060 Ti, 16 GB) with open-weight
Qwen2.5-Coder models (0.5B / 1.5B / 3B). Full auto-generated report: **[results/REPORT.md](results/REPORT.md)**.

![accuracy](results/figures/accuracy.png)

| model | shop · in-distribution (n=60) | shop · hand-written held-out (n=50) | Spider dev (n=1,034) |
|---|---|---|---|
| Qwen2.5-Coder-0.5B | 65.0 | 42.0 | 45.5 |
| **0.5B + GRPO** (this repo) | **91.7** (+26.7 ✱) | **64.0** (+22.0 ✱) | **49.8** (+4.4 ✱) |
| Qwen2.5-Coder-1.5B | 91.7 | 66.0 | 58.7 |
| 1.5B + GRPO (this repo) | 95.0 (+3.3) | 70.0 (+4.0) | 59.9 (+1.2) |
| Qwen2.5-Coder-3B | 83.3 | 82.0 | 63.1 |

Execution accuracy (%), greedy decoding. ✱ = significant vs. the same model before training
(exact McNemar test on paired outcomes, p < 0.05). 95% bootstrap CIs are in the report.

## Key findings

1. **RL on one database moved a 0.5B model up to the level of the 1.5B base model on that database.**
   About 7 minutes of GRPO added +26.7 points in-distribution and **+22.0 on hand-written held-out
   questions** (11 gained, 0 lost, p = 0.001). On both shop suites, 0.5B+GRPO is statistically
   indistinguishable from the 3×-larger base model.
2. **It transferred to an unseen benchmark instead of causing forgetting.** Training only on the shop DB
   raised **Spider dev** accuracy by +4.4 points (94 gained / 49 lost, p < 0.001). The failure taxonomy
   shows where the gain came from: **schema hallucinations** (referencing tables or columns that don't
   exist) fell from 33.7% to 25.2% of all Spider questions. The model learned to stick to the given schema
   in general.
3. **Scale and RL buy different things.** The 3B base model is the best general SQL writer (Spider 63.1,
   held-out 82.0), but it scores *below* the RL-tuned 1.5B on in-distribution shop questions (83.3 vs 95.0).
   Its errors are DB conventions it can't see in the schema: it looks up customer names in the
   `employees` table and writes `'Pending'` for a value stored as `'pending'`. RL against the real
   database teaches those conventions.
4. **Template validation splits overstate progress.** The shop "validation" split comes from the same
   templates as training. On it, 0.5B+GRPO looks as good as 1.5B (91.7); on the hand-written held-out
   suite it scores 28 points lower (64.0). Without the held-out suite the headline would be inflated.
5. **Reward shaping was a null result, and the report says so.** Giving 0.1 partial credit for SQL that runs
   but is wrong lowered the share of zero-gradient GRPO groups (0.40 vs 0.60 over the last 10 steps). It
   changed no eval metric (shaped − binary: +1.7 / −2.0 / −0.2 points, all p ≥ 0.88).
6. **Self-repair from error feedback appears with scale.** In the multi-turn env, feeding the DB's error
   message back raises Spider accuracy by +2.0 to +2.4 points for 1.5B and 3B (and held-out by +6 for 1.5B).
   It does nothing for 0.5B: in 86% of its retries, 0.5B resubmitted the *identical* failing query.
7. **RL mostly sharpens, but not only.** On the shop val set GRPO lifted pass@1 from 61.5 to 90.4 while
   pass@8 moved less (85 to 95), consistent with RL re-ranking answers the base model could already sample.
   On the held-out set pass@8 also rose (76 to 84), so some of the gain is genuinely new coverage.

## What's in the box

```mermaid
flowchart LR
    subgraph Env["RL environment"]
      D[(SQLite DBs<br/>Spider · synthetic shop)] --> O[observation:<br/>schema + question]
      X[sandboxed executor<br/>read-only · timeout · row cap] --> R[execution-match reward]
      M[multi-turn wrapper<br/>DB error feedback, no reward leak]
    end
    O --> P{{policy<br/>Qwen / Claude / any callable}}
    P -->|SQL| X
    R --> T[GRPO trainer<br/>TRL + LoRA]
    T -->|adapter| P
    P --> H[eval harness<br/>batched · greedy · multi-turn · pass@k]
    H --> J[(per-question JSONL)]
    J --> A[report: CIs · McNemar · failure taxonomy<br/>difficulty · held-out splits · charts]
```

| component | file | what it does |
|---|---|---|
| Environment | [sql_env/env.py](sql_env/env.py) | Gymnasium-style `reset()` / `step(sql)`; one question per episode |
| Multi-turn env | [sql_env/multiturn.py](sql_env/multiturn.py) | agent sees the DB's error and can retry; turn-penalized reward; **never reveals correctness** |
| Executor | [sql_env/executor.py](sql_env/executor.py) | runs untrusted model SQL: OS-level read-only, `query_only`, wall-clock timeout, row cap |
| Reward | [sql_env/reward.py](sql_env/reward.py) | execution match (multiset, or ordered if gold has `ORDER BY`); optional shaped variant |
| Training | [sql_env/train.py](sql_env/train.py) | GRPO via `trl.GRPOTrainer`, LoRA; the reward is the *same function* the evals score with |
| Data | [sql_env/data.py](sql_env/data.py), [synthetic.py](sql_env/synthetic.py), [heldout.py](sql_env/heldout.py) | Spider; a synthetic shop DB with templated train/val; a hand-written held-out suite (paraphrase + novel SQL shapes) |
| Eval harness | [sql_env/evals.py](sql_env/evals.py), [models.py](sql_env/models.py) | models × suites matrix, batched HF inference, greedy + multi-turn + pass@k, cached per-question records |
| Analysis | [sql_env/analysis.py](sql_env/analysis.py), [stats.py](sql_env/stats.py) | difficulty buckets, SQL-feature tags, 9-way failure taxonomy; bootstrap CIs, paired bootstrap, exact McNemar, unbiased pass@k |
| Report | [sql_env/report.py](sql_env/report.py) | regenerates [results/REPORT.md](results/REPORT.md) and the charts from raw records |
| Demo | [sql_env/ask.py](sql_env/ask.py), [server.py](sql_env/server.py) | ask the trained model questions in a CLI or a small local web UI |

## Design decisions worth calling out

- **Verifiable reward, same function everywhere.** Training, the benchmark and the eval report all call
  `compute_reward`. The number GRPO optimizes is exactly the number reported, so nothing gets lost
  translating between a training metric and an eval metric.
- **Leak-free multi-turn feedback.** The retry loop only returns what a deployed system could observe (the
  DB's own error text). If the env said "wrong answer, try again", a policy could search against the grader,
  and multi-turn accuracy would measure grader leakage instead of model skill.
- **Paired statistics.** Every model answers the same questions, so comparisons use McNemar and the paired
  bootstrap rather than overlapping CIs. On n=50, a 4-point gap is two questions. The report says
  when a difference is not significant (e.g. 1.5B+GRPO vs. 1.5B, p = 0.5).
- **A held-out set written separately from the generator.** Tests check that no held-out question appears in
  the training template pool, and that every gold query runs and returns rows. The questions name the
  columns they want ("names only"), so the projection isn't a guessing game.
- **Raw records, not just aggregates.** Each run writes one JSONL record per question (prediction, failure
  type, difficulty, turns, samples). New slices need no GPU time, and every number in the report traces
  back to concrete predictions.
- **Untrusted-code sandbox.** Model SQL runs on a read-only connection with a progress-handler timeout
  that works on Windows (no `SIGALRM`) and a row cap.

## Reproduce

```bash
pip install -r requirements.txt                      # torch w/ CUDA, transformers, trl, peft, datasets

# 1. RL: train 0.5B with GRPO on the synthetic shop DB (~7 min on a 16 GB GPU)
python -m sql_env.train --source synthetic --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --num-examples 300 --max-steps 200 --num-generations 8 --learning-rate 2e-5 \
  --reward binary --output-dir checkpoints/grpo-0.5b-binary          # or --reward shaped

# 2. Evals: every model x {shop_val, shop_heldout, spider_dev}; cached per (model, suite)
python -m sql_env.evals --models qwen0.5b,qwen0.5b-grpo-binary,qwen0.5b-grpo-shaped,qwen1.5b,qwen1.5b-grpo-shop,qwen3b

# 3. Report: tables, significance tests, charts -> results/REPORT.md
python -m sql_env.report

# Tests (CPU-only, no GPU; the eval loop is tested with a scripted fake model)
pytest tests/test_evals_toolkit.py tests/test_env.py tests/test_executor.py tests/test_reward.py \
       tests/test_benchmark.py tests/test_synthetic.py tests/test_train.py
```

The `qwen1.5b-grpo-shop` adapter is from an earlier run (LoRA r=16, lr 1e-5, 4 generations, 150 steps, 300
examples). Its accuracy here (91.7 to 95.0) is lower than the earlier ad-hoc benchmark's (93.3 to 96.7)
because the harness changed (batched decoding, 256-token budget). All numbers in this README come
from the current harness.

### Use the environment directly

```python
from sql_env import SQLEnv
from sql_env.multiturn import MultiTurnSQLEnv

env = SQLEnv(split="validation")                     # Spider dev
obs, info = env.reset(task_idx=0)                    # schema + question
obs, reward, terminated, truncated, info = env.step("SELECT count(*) FROM singer")
print(reward, info["failure"])                       # 1.0 match / 0.0 + why (schema_hallucination, wrong_values, ...)

env = MultiTurnSQLEnv(split="validation", max_turns=3, turn_penalty=0.1)
obs, _ = env.reset(task_idx=0)
obs, reward, terminated, truncated, info = env.step("SELECT count(*) FROM singers")
print(obs)                                           # "Your query failed ... no such table: singers ..."
```

### Ask the trained model questions

```bash
python -m sql_env.ask --adapter checkpoints/grpo-shop       # CLI
python -m sql_env.server --adapter checkpoints/grpo-shop    # web UI at http://127.0.0.1:8000
```

## Limitations and next steps

- **One training seed per configuration.** The paired tests capture question-sampling noise, not
  run-to-run training variance. Next step: 3 seeds per arm, report the mean ± sd of the effect.
- **Small shop suites** (60 / 50 questions), so CIs are wide; the Spider numbers (n=1,034) are the tight ones.
- **Execution match has false positives**: a wrong query can return the right rows by coincidence on a
  small DB. Spider's test-suite accuracy (several DB instances per schema) would tighten this.
- **Training data saturates**: by the end of training 40–70% of GRPO groups have zero reward variance and
  give no gradient. A curriculum of harder templates (or training on Spider train) is the obvious next lever,
  more than reward shaping.
- **Multi-turn RL**: the multi-turn env exists and is evaluated, but training used the single-turn reward.
  Training the 0.5B model *on* the retry loop is the natural experiment for the self-repair finding.
- Bigger benchmarks (BIRD) and an efficiency-aware reward (`executor` already records `elapsed_s`).
