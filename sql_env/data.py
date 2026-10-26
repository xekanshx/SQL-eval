"""Loads the Spider text-to-SQL benchmark: questions/gold-SQL pairs plus the
SQLite database each question refers to.

Two separate sources are used because no single HF repo ships both:
  - questions + gold SQL: ``xlangai/spider`` dataset
  - the actual .sqlite files: ``prem-research/spider`` dataset repo

Database files are fetched lazily (only the ones a split actually needs) and
cached under ``data/databases/<db_id>/<db_id>.sqlite`` so repeat runs don't
re-download anything.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_CACHE_DIR = DATA_DIR / "databases"

QUESTIONS_REPO = "xlangai/spider"
DATABASES_REPO = "prem-research/spider"


@dataclass(frozen=True)
class SpiderExample:
    """One raw Spider record: a question, its gold SQL, and which DB it's against."""

    db_id: str
    question: str
    query: str


def load_split(split: str) -> list[SpiderExample]:
    """Load Spider's 'train' or 'validation' (dev) split.

    Requires network access on first call (HF Hub); the ``datasets`` library
    caches the download under ~/.cache/huggingface afterwards.
    """
    from datasets import load_dataset

    if split not in ("train", "validation"):
        raise ValueError(f"split must be 'train' or 'validation', got {split!r}")

    ds = load_dataset(QUESTIONS_REPO, split=split)
    return [
        SpiderExample(db_id=row["db_id"], question=row["question"], query=row["query"])
        for row in ds
    ]


def get_db_path(db_id: str) -> Path:
    """Return a local path to ``db_id``'s SQLite file, downloading it on first use."""
    cached = DB_CACHE_DIR / db_id / f"{db_id}.sqlite"
    if cached.exists():
        return cached

    from huggingface_hub import hf_hub_download

    cached.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=DATABASES_REPO,
        repo_type="dataset",
        filename=f"database/{db_id}/{db_id}.sqlite",
    )
    # hf_hub_download returns a path inside the shared HF cache; copy it into
    # our own cache dir so SQLEnv has a stable, predictable path to open.
    data = Path(downloaded).read_bytes()
    cached.write_bytes(data)
    return cached


def iter_db_ids(examples: list[SpiderExample]) -> Iterator[str]:
    seen: set[str] = set()
    for ex in examples:
        if ex.db_id not in seen:
            seen.add(ex.db_id)
            yield ex.db_id
