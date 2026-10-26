"""The single prompt text shared between training (train.py) and evaluation
(benchmark.py) -- keeping it in one place means a trained model is always
evaluated with the exact prompt it was trained against.
"""

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given the schema and question, write a single "
    "SQLite query that answers the question. Respond with ONLY the SQL query, "
    "no explanation, no markdown code fences."
)
