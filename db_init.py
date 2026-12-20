"""Initialize and seed the local e-commerce SQLite database (`business.db`)."""

from __future__ import annotations

import os
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_DB_PATH = Path(os.getenv("SQLITE_DB_PATH", "business.db"))


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    region TEXT NOT NULL,
    segment TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL,
    stock_qty INTEGER NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    shipping_region TEXT NOT NULL,
    total_amount REAL NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    discount REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
"""


CUSTOMERS_SEED = [
    ("Alice Johnson", "alice.johnson@example.com", "North America", "Enterprise", "2024-02-14"),
    ("Marcus Chen", "marcus.chen@example.com", "North America", "SMB", "2024-04-03"),
    ("Sofia Rodriguez", "sofia.rodriguez@example.com", "Latin America", "Consumer", "2024-05-19"),
    ("Liam O'Connor", "liam.oconnor@example.com", "Europe", "Enterprise", "2024-06-11"),
    ("Emma Dubois", "emma.dubois@example.com", "Europe", "SMB", "2024-07-22"),
    ("Kenji Takahashi", "kenji.takahashi@example.com", "Asia-Pacific", "Enterprise", "2024-08-09"),
    ("Priya Patel", "priya.patel@example.com", "Asia-Pacific", "SMB", "2024-09-15"),
    ("Noah Williams", "noah.williams@example.com", "North America", "Consumer", "2024-10-01"),
    ("Clara Muller", "clara.muller@example.com", "Europe", "Consumer", "2024-10-27"),
    ("Mateo Silva", "mateo.silva@example.com", "Latin America", "SMB", "2024-11-12"),
    ("Hannah Kim", "hannah.kim@example.com", "Asia-Pacific", "Consumer", "2024-12-04"),
    ("Daniel Brooks", "daniel.brooks@example.com", "North America", "Enterprise", "2025-01-18"),
    ("Isabella Rossi", "isabella.rossi@example.com", "Europe", "SMB", "2025-02-07"),
    ("Lucas Fernandez", "lucas.fernandez@example.com", "Latin America", "Enterprise", "2025-03-14"),
    ("Chloe Martin", "chloe.martin@example.com", "North America", "SMB", "2025-04-02"),
    ("Arjun Mehta", "arjun.mehta@example.com", "Asia-Pacific", "Enterprise", "2025-04-29"),
    ("Olivia Taylor", "olivia.taylor@example.com", "Europe", "Consumer", "2025-05-20"),
    ("Ethan Brown", "ethan.brown@example.com", "North America", "Consumer", "2025-06-11"),
    ("Camila Torres", "camila.torres@example.com", "Latin America", "Consumer", "2025-07-03"),
    ("Mei Lin", "mei.lin@example.com", "Asia-Pacific", "SMB", "2025-08-16"),
]

PRODUCTS_SEED = [
    ("ProBook 14 Laptop", "Electronics", 1199.00, 35),
    ("NoiseCancel Headphones", "Electronics", 249.50, 80),
    ("4K USB-C Monitor", "Electronics", 429.00, 45),
    ("Wireless Mechanical Keyboard", "Electronics", 139.00, 110),
    ("Smart Espresso Maker", "Home & Kitchen", 349.00, 28),
    ("Chef Stainless Knife Set", "Home & Kitchen", 129.99, 64),
    ("Air Purifier HEPA Pro", "Home & Kitchen", 199.00, 52),
    ("Ergonomic Mesh Chair", "Office Supplies", 389.00, 30),
    ("Standing Desk Converter", "Office Supplies", 219.00, 42),
    ("Archival Notebook 3-Pack", "Office Supplies", 24.50, 240),
    ("Merino Travel Hoodie", "Apparel", 98.00, 95),
    ("All-Weather Rain Jacket", "Apparel", 145.00, 70),
    ("Performance Running Tee", "Apparel", 38.00, 160),
    ("Adjustable Dumbbell Set", "Fitness", 299.00, 25),
    ("Cork Grip Yoga Mat", "Fitness", 59.00, 130),
    ("Hydration Insulated Flask", "Fitness", 32.00, 185),
]


def init_db(db_path: str | Path = DEFAULT_DB_PATH, seed: int = 42) -> dict[str, int]:
    """Create the e-commerce schema and seed deterministic sample records.

    Returns a dictionary with row counts per table.
    """
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(SCHEMA_SQL)

        conn.executemany(
            """
            INSERT INTO customers (name, email, region, segment, signup_date)
            VALUES (?, ?, ?, ?, ?)
            """,
            CUSTOMERS_SEED,
        )

        conn.executemany(
            """
            INSERT INTO products (name, category, unit_price, stock_qty)
            VALUES (?, ?, ?, ?)
            """,
            PRODUCTS_SEED,
        )

        # Fetch inserted customer regions and product prices for consistent order generation
        customer_rows = conn.execute(
            "SELECT customer_id, region FROM customers ORDER BY customer_id"
        ).fetchall()
        product_rows = conn.execute(
            "SELECT product_id, unit_price FROM products ORDER BY product_id"
        ).fetchall()

        statuses = ["completed", "completed", "completed", "shipped", "shipped", "processing", "cancelled", "returned"]
        discounts = [0.0, 0.0, 0.0, 0.05, 0.10, 0.15]
        start_date = date(2025, 1, 5)

        num_orders = 50
        order_item_rows: list[tuple[int, int, int, float, float]] = []

        for order_id in range(1, num_orders + 1):
            cust_id, cust_region = rng.choice(customer_rows)
            order_dt = start_date + timedelta(days=rng.randint(0, 510))
            status = rng.choice(statuses)

            # Most orders ship to the customer's home region; occasional cross-region shipping
            shipping_region = (
                cust_region
                if rng.random() < 0.85
                else rng.choice(["North America", "Europe", "Asia-Pacific", "Latin America"])
            )

            # Pick 1 to 3 unique products per order
            item_count = rng.choices([1, 2, 3], weights=[0.35, 0.45, 0.20], k=1)[0]
            chosen_products = rng.sample(product_rows, k=item_count)

            order_total = 0.0
            for prod_id, unit_price in chosen_products:
                qty = rng.randint(1, 4)
                discount = rng.choice(discounts)
                line_total = qty * unit_price * (1.0 - discount)
                order_total += line_total
                order_item_rows.append((order_id, prod_id, qty, unit_price, discount))

            conn.execute(
                """
                INSERT INTO orders (order_id, customer_id, order_date, status, shipping_region, total_amount)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (order_id, cust_id, order_dt.isoformat(), status, shipping_region, round(order_total, 2)),
            )

        conn.executemany(
            """
            INSERT INTO order_items (order_id, product_id, quantity, unit_price, discount)
            VALUES (?, ?, ?, ?, ?)
            """,
            order_item_rows,
        )

        conn.commit()

        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("customers", "products", "orders", "order_items")
        }
        return counts
    finally:
        conn.close()


if __name__ == "__main__":
    counts = init_db()
    total = sum(counts.values())
    print(f"Initialized SQLite database at '{DEFAULT_DB_PATH.resolve()}':")
    for table_name, row_count in counts.items():
        print(f"  - {table_name}: {row_count} rows")
    print(f"Total seeded rows: {total}")
