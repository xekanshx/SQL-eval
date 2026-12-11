"""A hand-written, held-out eval suite for the synthetic shop DB.

Why this exists: ``synthetic.load_split('train')`` and ``('validation')`` are
two random draws from the *same* template pool, so the validation split
mostly measures whether a model memorized the templates. This suite was
written by hand, separately from the templates, and has two parts:

  - ``paraphrase``: query shapes the templates *do* cover, asked in wording
    the templates never use ("headcount", "priciest", "tally"...). Tests
    whether training transferred beyond surface phrasing.
  - ``novel``: query shapes the templates never produce (HAVING, subqueries,
    LEFT JOIN, date functions, CASE, multi-hop joins). Tests whether the
    model can compose SQL it was never rewarded for on this DB.

Each question asks for exactly the columns the gold SQL returns ("give just
the name") because execution match compares whole rows -- an extra column is
scored as wrong, and this suite is meant to test SQL ability, not guessing
the expected projection.

Exposes ``load_split('heldout')`` / ``get_db_path`` so it is a drop-in
``source`` for :class:`sql_env.env.SQLEnv`.
"""
from __future__ import annotations

from .data import SpiderExample as Example
from .synthetic import DB_ID, get_db_path  # noqa: F401 -- re-exported as part of the source interface

PARAPHRASE: list[tuple[str, str]] = [
    ("What's our total customer headcount?", "SELECT COUNT(*) FROM customers"),
    ("Count the staff on payroll.", "SELECT COUNT(*) FROM employees"),
    ("How many distinct items are in the catalog?", "SELECT COUNT(*) FROM products"),
    ("Tally every order ever placed.", "SELECT COUNT(*) FROM orders"),
    ("How many shoppers live in Seattle?", "SELECT COUNT(*) FROM customers WHERE city = 'Seattle'"),
    ("Who are our Denver-based customers? Give just their names.", "SELECT name FROM customers WHERE city = 'Denver'"),
    ("Name the single priciest item we sell.", "SELECT name FROM products ORDER BY price DESC LIMIT 1"),
    ("Give me the names of the 3 lowest-priced products.", "SELECT name FROM products ORDER BY price ASC LIMIT 3"),
    ("What's the mean product price?", "SELECT AVG(price) FROM products"),
    ("What does the typical employee earn on average?", "SELECT AVG(salary) FROM employees"),
    ("Top salary in Engineering?", "SELECT MAX(salary) FROM employees WHERE department = 'Engineering'"),
    ("How big is the Support team?", "SELECT COUNT(*) FROM employees WHERE department = 'Support'"),
    ("How many orders are still pending?", "SELECT COUNT(*) FROM orders WHERE status = 'pending'"),
    ("How many orders got cancelled?", "SELECT COUNT(*) FROM orders WHERE status = 'cancelled'"),
    ("Which kitchen items do we carry? Names only.", "SELECT name FROM products WHERE category = 'Kitchen'"),
    ("Break down customer count by city (city and count).", "SELECT city, COUNT(*) FROM customers GROUP BY city"),
    ("For each department, what's the average pay? Show department and average.", "SELECT department, AVG(salary) FROM employees GROUP BY department"),
    ("Which items go for over 300 dollars? Names only.", "SELECT name FROM products WHERE price > 300"),
    ("Which staff members make above 100k? Names only.", "SELECT name FROM employees WHERE salary > 100000"),
    (
        "What's the grand total of sales revenue (quantity times price over all order lines)?",
        "SELECT SUM(oi.quantity * p.price) FROM order_items oi JOIN products p ON p.id = oi.product_id",
    ),
    (
        "How many orders did Parker Kim make?",
        "SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id WHERE c.name = 'Parker Kim'",
    ),
    (
        "How many orders went through Avery Davis?",
        "SELECT COUNT(*) FROM orders o JOIN employees e ON e.id = o.employee_id WHERE e.name = 'Avery Davis'",
    ),
    ("How many orders came in after June 1st 2024?", "SELECT COUNT(*) FROM orders WHERE order_date > '2024-06-01'"),
    ("Average price for toys?", "SELECT AVG(price) FROM products WHERE category = 'Toys'"),
]

NOVEL: list[tuple[str, str]] = [
    ("Which cities have more than 3 customers? Give just the city.", "SELECT city FROM customers GROUP BY city HAVING COUNT(*) > 3"),
    (
        "Which departments have an average salary above 70000? Give just the department.",
        "SELECT department FROM employees GROUP BY department HAVING AVG(salary) > 70000",
    ),
    (
        "Which products cost more than the average product price? Names only.",
        "SELECT name FROM products WHERE price > (SELECT AVG(price) FROM products)",
    ),
    (
        "Which employees earn more than the average salary? Names only.",
        "SELECT name FROM employees WHERE salary > (SELECT AVG(salary) FROM employees)",
    ),
    (
        "What is the name of the lowest-paid employee?",
        "SELECT name FROM employees ORDER BY salary ASC LIMIT 1",
    ),
    (
        "Which category has the most expensive average price? Give just the category.",
        "SELECT category FROM products GROUP BY category ORDER BY AVG(price) DESC LIMIT 1",
    ),
    (
        "How many orders were placed in March 2024?",
        "SELECT COUNT(*) FROM orders WHERE strftime('%Y-%m', order_date) = '2024-03'",
    ),
    (
        "How many customers signed up in the second half of 2024 (July onward)?",
        "SELECT COUNT(*) FROM customers WHERE signup_date >= '2024-07-01'",
    ),
    (
        "For each order status, how many orders are there? Show status and count.",
        "SELECT status, COUNT(*) FROM orders GROUP BY status",
    ),
    (
        "What is the total revenue per product category? Show category and revenue.",
        "SELECT p.category, SUM(oi.quantity * p.price) FROM order_items oi JOIN products p ON p.id = oi.product_id GROUP BY p.category",
    ),
    (
        "Which customer has placed the most orders? Give just the name.",
        "SELECT c.name FROM orders o JOIN customers c ON c.id = o.customer_id GROUP BY c.id ORDER BY COUNT(*) DESC LIMIT 1",
    ),
    (
        "Which employee has handled the most orders? Give just the name.",
        "SELECT e.name FROM orders o JOIN employees e ON e.id = o.employee_id GROUP BY e.id ORDER BY COUNT(*) DESC LIMIT 1",
    ),
    (
        "Which city's customers placed the most orders? Give just the city.",
        "SELECT c.city FROM orders o JOIN customers c ON c.id = o.customer_id GROUP BY c.city ORDER BY COUNT(*) DESC LIMIT 1",
    ),
    (
        "How many units of Toys products have been ordered in total?",
        "SELECT SUM(oi.quantity) FROM order_items oi JOIN products p ON p.id = oi.product_id WHERE p.category = 'Toys'",
    ),
    (
        "How many distinct customers have at least one delivered order?",
        "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status = 'delivered'",
    ),
    (
        "How many orders contain more than 2 line items?",
        "SELECT COUNT(*) FROM (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(*) > 2)",
    ),
    (
        "What is the average number of line items per order?",
        "SELECT AVG(cnt) FROM (SELECT COUNT(*) AS cnt FROM order_items GROUP BY order_id)",
    ),
    (
        "List the names of customers who have never placed a cancelled order.",
        "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders WHERE status = 'cancelled')",
    ),
    (
        "Which products were bought by customers from Boston? Distinct product names only.",
        "SELECT DISTINCT p.name FROM orders o JOIN customers c ON c.id = o.customer_id "
        "JOIN order_items oi ON oi.order_id = o.id JOIN products p ON p.id = oi.product_id WHERE c.city = 'Boston'",
    ),
    (
        "What is the difference between the highest and lowest employee salary?",
        "SELECT MAX(salary) - MIN(salary) FROM employees",
    ),
    (
        "How many products cost between 50 and 150 dollars inclusive?",
        "SELECT COUNT(*) FROM products WHERE price BETWEEN 50 AND 150",
    ),
    (
        "List product names whose name contains the word 'Desk'.",
        "SELECT name FROM products WHERE name LIKE '%Desk%'",
    ),
    (
        "Which customers share a last name with an employee? Give the customer names.",
        "SELECT c.name FROM customers c WHERE substr(c.name, instr(c.name, ' ') + 1) IN "
        "(SELECT substr(e.name, instr(e.name, ' ') + 1) FROM employees e)",
    ),
    (
        "How many orders in each month of 2024? Show the month as YYYY-MM and the count.",
        "SELECT strftime('%Y-%m', order_date), COUNT(*) FROM orders GROUP BY strftime('%Y-%m', order_date)",
    ),
    (
        "What is the total revenue from delivered orders only?",
        "SELECT SUM(oi.quantity * p.price) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
        "JOIN products p ON p.id = oi.product_id WHERE o.status = 'delivered'",
    ),
    (
        "For each department, how many employees earn over 60000? Show department and count, "
        "including departments where the count is zero.",
        "SELECT department, SUM(CASE WHEN salary > 60000 THEN 1 ELSE 0 END) FROM employees GROUP BY department",
    ),
]


def examples() -> list[tuple[str, str, str]]:
    """All (subset, question, gold_sql) triples."""
    return [("paraphrase", q, s) for q, s in PARAPHRASE] + [("novel", q, s) for q, s in NOVEL]


def load_split(split: str) -> list[Example]:
    if split not in ("heldout", "paraphrase", "novel"):
        raise ValueError(f"split must be 'heldout', 'paraphrase' or 'novel', got {split!r}")
    return [
        Example(db_id=DB_ID, question=q, query=s)
        for subset, q, s in examples()
        if split == "heldout" or subset == split
    ]
