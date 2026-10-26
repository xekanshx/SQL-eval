"""A small synthetic SQLite database (a toy online shop) plus a template-
based generator of natural-language question / gold-SQL pairs for it.

Unlike Spider -- many schemas, a handful of questions each, meant to teach
general schema understanding -- this is one fixed schema with many
generated questions. Training/benchmarking against it specializes a model
on *this* database, the way you'd actually deploy a text-to-SQL assistant
for your own data.

Exposes the same ``load_split(split)`` / ``get_db_path(db_id)`` interface as
:mod:`sql_env.data`, so it's a drop-in ``source`` for :class:`sql_env.env.SQLEnv`.
"""
from __future__ import annotations

import random
import sqlite3
from pathlib import Path

from .data import SpiderExample as Example

DB_ID = "shop"
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "shop.sqlite"

SCHEMA_SQL = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    salary INTEGER NOT NULL,
    hire_date TEXT NOT NULL
);

CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    order_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL
);
"""

CITIES = ["Austin", "Denver", "Seattle", "Boston", "Atlanta", "Phoenix"]
DEPARTMENTS = ["Sales", "Support", "Engineering", "Warehouse"]
CATEGORIES = ["Electronics", "Kitchen", "Outdoor", "Office", "Toys"]
STATUSES = ["pending", "shipped", "delivered", "cancelled"]

FIRST_NAMES = [
    "Alex", "Jamie", "Morgan", "Taylor", "Jordan", "Casey", "Riley", "Avery", "Drew", "Quinn",
    "Sam", "Reese", "Blake", "Harper", "Rowan", "Skyler", "Hayden", "Emerson", "Finley", "Parker",
]
LAST_NAMES = [
    "Nguyen", "Smith", "Garcia", "Patel", "Kim", "Johnson", "Brown", "Lee", "Martinez", "Davis",
    "Clark", "Walker", "Young", "Hall", "Allen", "King", "Wright", "Scott", "Green", "Adams",
]

PRODUCT_NAMES = {
    "Electronics": ["Wireless Mouse", "USB-C Hub", "Bluetooth Speaker", "Noise Cancelling Headphones", "Webcam"],
    "Kitchen": ["Stand Mixer", "Cast Iron Skillet", "French Press", "Electric Kettle", "Cutting Board"],
    "Outdoor": ["Camping Tent", "Hiking Backpack", "Sleeping Bag", "Trekking Poles", "Water Filter"],
    "Office": ["Standing Desk", "Ergonomic Chair", "Desk Lamp", "Whiteboard", "Monitor Stand"],
    "Toys": ["Building Blocks", "Puzzle Set", "Remote Car", "Board Game", "Action Figure"],
}


def _rand_date(rng: random.Random, year: int = 2024) -> str:
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"{year:04d}-{month:02d}-{day:02d}"


def _unique_names(rng: random.Random, n: int) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        names.add(f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}")
    return list(names)


def build_db(path: Path = DB_PATH, seed: int = 0, force: bool = False) -> Path:
    """Create the synthetic shop DB. Idempotent: skips rebuilding if the
    file already exists, so repeated ``load_split``/``get_db_path`` calls
    (e.g. once per training step) don't regenerate it every time.
    """
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_SQL)

    customer_names = _unique_names(rng, 18)
    customers = [(i + 1, name, rng.choice(CITIES), _rand_date(rng)) for i, name in enumerate(customer_names)]
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)

    employee_names = _unique_names(rng, 10)
    employees = [
        (i + 1, name, rng.choice(DEPARTMENTS), rng.randint(45_000, 120_000), _rand_date(rng, 2022))
        for i, name in enumerate(employee_names)
    ]
    conn.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?)", employees)

    products = []
    pid = 1
    for category, names in PRODUCT_NAMES.items():
        for name in names:
            products.append((pid, name, category, round(rng.uniform(8, 400), 2)))
            pid += 1
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)

    orders = [
        (oid, rng.randint(1, len(customers)), rng.randint(1, len(employees)), _rand_date(rng), rng.choice(STATUSES))
        for oid in range(1, 81)
    ]
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)

    order_items = []
    item_id = 1
    for order in orders:
        for _ in range(rng.randint(1, 4)):
            order_items.append((item_id, order[0], rng.randint(1, len(products)), rng.randint(1, 5)))
            item_id += 1
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?)", order_items)

    conn.commit()
    conn.close()
    return path


def get_db_path(db_id: str) -> Path:
    if db_id != DB_ID:
        raise ValueError(f"unknown db_id: {db_id!r} (this source only has {DB_ID!r})")
    return build_db()


# ---------------------------------------------------------------------------
# Question / SQL templates, grounded in the DB's actual data
# ---------------------------------------------------------------------------

def _col(conn: sqlite3.Connection, sql: str) -> list:
    return [r[0] for r in conn.execute(sql).fetchall()]


def _all_examples(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Every (question, sql) pair the templates below can produce against
    this DB. Enumerated (not sampled) so every call sees the full, fixed
    pool -- randomness only decides which subset ``generate_examples`` draws.
    """
    cities = _col(conn, "SELECT DISTINCT city FROM customers")
    categories = _col(conn, "SELECT DISTINCT category FROM products")
    departments = _col(conn, "SELECT DISTINCT department FROM employees")
    statuses = _col(conn, "SELECT DISTINCT status FROM orders")
    customer_names = _col(conn, "SELECT name FROM customers")
    employee_names = _col(conn, "SELECT name FROM employees")

    out: list[tuple[str, str]] = [
        ("How many customers are there in total?", "SELECT COUNT(*) FROM customers"),
        ("How many products do we sell?", "SELECT COUNT(*) FROM products"),
        ("How many orders have been placed?", "SELECT COUNT(*) FROM orders"),
        ("How many employees do we have?", "SELECT COUNT(*) FROM employees"),
        ("What are all the cities our customers are from?", "SELECT DISTINCT city FROM customers"),
        ("What product categories do we sell?", "SELECT DISTINCT category FROM products"),
        ("What are the possible order statuses?", "SELECT DISTINCT status FROM orders"),
        ("What is the average salary across all employees?", "SELECT AVG(salary) FROM employees"),
        ("What is the average price across all products?", "SELECT AVG(price) FROM products"),
        (
            "What is the total revenue from all orders?",
            "SELECT SUM(oi.quantity * p.price) FROM order_items oi JOIN products p ON p.id = oi.product_id",
        ),
        (
            "Which product has been ordered the most, by total quantity?",
            "SELECT p.name FROM order_items oi JOIN products p ON p.id = oi.product_id "
            "GROUP BY p.name ORDER BY SUM(oi.quantity) DESC LIMIT 1",
        ),
        ("How many customers are there in each city?", "SELECT city, COUNT(*) FROM customers GROUP BY city"),
        ("What is the average salary in each department?", "SELECT department, AVG(salary) FROM employees GROUP BY department"),
        ("What is the average price of products in each category?", "SELECT category, AVG(price) FROM products GROUP BY category"),
    ]

    for city in cities:
        out.append((f"How many customers are from {city}?", f"SELECT COUNT(*) FROM customers WHERE city = '{city}'"))
        out.append((f"List the names of customers from {city}.", f"SELECT name FROM customers WHERE city = '{city}'"))

    for category in categories:
        out.append((f"How many products are in the {category} category?", f"SELECT COUNT(*) FROM products WHERE category = '{category}'"))
        out.append((f"What is the average price of {category} products?", f"SELECT AVG(price) FROM products WHERE category = '{category}'"))
        out.append((f"List the names of products in the {category} category.", f"SELECT name FROM products WHERE category = '{category}'"))

    for department in departments:
        out.append((f"How many employees work in {department}?", f"SELECT COUNT(*) FROM employees WHERE department = '{department}'"))
        out.append((f"What is the highest salary in the {department} department?", f"SELECT MAX(salary) FROM employees WHERE department = '{department}'"))
        out.append((f"What is the average salary in the {department} department?", f"SELECT AVG(salary) FROM employees WHERE department = '{department}'"))

    for status in statuses:
        out.append((f"How many orders have status '{status}'?", f"SELECT COUNT(*) FROM orders WHERE status = '{status}'"))

    for n in (1, 3, 5, 10):
        out.append((f"What are the {n} most expensive products?", f"SELECT name FROM products ORDER BY price DESC LIMIT {n}"))
        out.append((f"What are the {n} cheapest products?", f"SELECT name FROM products ORDER BY price ASC LIMIT {n}"))

    for threshold in (20, 60, 100, 150, 200, 300):
        out.append((f"Which products cost more than {threshold} dollars?", f"SELECT name FROM products WHERE price > {threshold}"))

    for salary in (50_000, 60_000, 70_000, 80_000, 90_000, 100_000, 110_000):
        out.append((f"Which employees earn more than {salary}?", f"SELECT name FROM employees WHERE salary > {salary}"))

    for date in ("2024-03-01", "2024-06-01", "2024-09-01"):
        out.append((f"How many orders were placed after {date}?", f"SELECT COUNT(*) FROM orders WHERE order_date > '{date}'"))

    for name in customer_names:
        out.append((
            f"How many orders has {name} placed?",
            f"SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id WHERE c.name = '{name}'",
        ))
        out.append((
            f"How much has {name} spent in total?",
            "SELECT SUM(oi.quantity * p.price) FROM orders o "
            "JOIN order_items oi ON oi.order_id = o.id "
            "JOIN products p ON p.id = oi.product_id "
            f"JOIN customers c ON c.id = o.customer_id WHERE c.name = '{name}'",
        ))

    for name in employee_names:
        out.append((
            f"How many orders has {name} handled?",
            f"SELECT COUNT(*) FROM orders o JOIN employees e ON e.id = o.employee_id WHERE e.name = '{name}'",
        ))

    return out


def generate_examples(n: int, seed: int) -> list[Example]:
    """Draw ``n`` (question, sql) pairs from the full template pool.

    If ``n`` exceeds the pool size, the pool is repeated (shuffled each
    time) rather than erroring -- duplicate patterns are fine for RL
    training, since each repeat still gives a fresh scored rollout.
    """
    conn = sqlite3.connect(build_db())
    try:
        pool = _all_examples(conn)
    finally:
        conn.close()

    rng = random.Random(seed)
    chosen: list[tuple[str, str]] = []
    while len(chosen) < n:
        batch = pool[:]
        rng.shuffle(batch)
        chosen.extend(batch)
    chosen = chosen[:n]
    return [Example(db_id=DB_ID, question=q, query=sql) for q, sql in chosen]


def load_split(split: str) -> list[Example]:
    """'train' and 'validation' are disjoint-seed draws from the *same*
    template pool, not a held-out schema -- there's only one schema here.
    Good enough to measure "did training help on this DB", but don't read
    this as a Spider-style generalization split.
    """
    if split == "train":
        return generate_examples(n=300, seed=0)
    if split == "validation":
        return generate_examples(n=60, seed=1)
    raise ValueError(f"split must be 'train' or 'validation', got {split!r}")
