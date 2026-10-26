"""A tiny local web app for sql_env.ask: loads the model once, serves a
single JSON endpoint, and serves the static frontend in web/.

Usage:
    python -m sql_env.server --adapter checkpoints/grpo-shop
    # then open http://127.0.0.1:8000

This is meant as a quick local UI, not a production deployment: the model
runs in-process (no auth, no queueing, single worker), same as ask.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import synthetic
from .benchmark import make_local_model_policy
from .env import schema_text
from .executor import execute_query

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="sql_env ask server")
_state: dict = {}


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    sql: str
    ok: bool
    columns: list[str] = []
    rows: list[list] = []
    error: str | None = None
    truncated: bool = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/api/info")
def info() -> dict:
    return {"model": _state["model"], "adapter": _state["adapter"], "db_id": synthetic.DB_ID}


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    observation = f"-- Database schema ({synthetic.DB_ID})\n{_state['schema']}\n\n-- Question\n{req.question}"
    sql = _state["policy"](observation)

    result = execute_query(_state["db_path"], sql)
    if not result.ok:
        return AskResponse(sql=sql, ok=False, error=result.error)
    return AskResponse(
        sql=sql,
        ok=True,
        columns=result.columns,
        rows=[list(row) for row in result.rows[:200]],
        truncated=result.truncated,
    )


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve a local UI for asking the shop DB questions.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA checkpoint dir, e.g. checkpoints/grpo-shop")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    db_path = str(synthetic.get_db_path(synthetic.DB_ID))
    print(f"Loading {args.model}" + (f" + adapter {args.adapter} ..." if args.adapter else " (base model, untrained) ..."))
    _state["policy"] = make_local_model_policy(args.model, adapter_path=args.adapter)
    _state["db_path"] = db_path
    _state["schema"] = schema_text(db_path)
    _state["model"] = args.model
    _state["adapter"] = args.adapter

    print(f"Ready. Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
