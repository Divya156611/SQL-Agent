"""Read-only SQLite connection, schema inspection, and SQL safety guardrails."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_DB_PATH = os.getenv("SQLITE_DB_PATH", "business.db")
MAX_ROWS = 200

FORBIDDEN_KEYWORDS = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "REPLACE",
        "CREATE",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "EXPLAIN",
        "TRIGGER",
    }
)


class SQLGuardrailError(ValueError):
    """Raised when a SQL query violates strict read-only safety guardrails."""


def _build_readonly_uri(db_path: str | Path) -> str:
    """Return a SQLite read-only URI (`file:...?mode=ro`)."""
    raw = str(db_path)
    if raw == "business.db":
        return "file:business.db?mode=ro"
    return f"{Path(raw).resolve().as_uri()}?mode=ro"


def get_readonly_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open the SQLite database in strict read-only URI mode."""
    path_obj = Path(db_path)
    if not path_obj.exists():
        raise FileNotFoundError(
            f"SQLite database not found at '{path_obj}'. Run `uv run python db_init.py` first."
        )

    uri = _build_readonly_uri(db_path)
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _strip_comments_and_strings(sql: str) -> str:
    """Replace SQL string literals and strip comments for safe keyword/semicolon inspection."""
    result: list[str] = []
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        # Single-line comment: -- ...
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline_idx = sql.find("\n", i + 2)
            if newline_idx == -1:
                break
            result.append(" ")
            i = newline_idx + 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end_idx = sql.find("*/", i + 2)
            if end_idx == -1:
                raise SQLGuardrailError("Unclosed block comment in SQL query.")
            result.append(" ")
            i = end_idx + 2
            continue

        # Single-quoted string literal or double-quoted identifier
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    # Escaped doubled quote inside literal/identifier
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            result.append(" '' " if quote == "'" else " __ID__ ")
            continue

        result.append(ch)
        i += 1

    return "".join(result)


def validate_read_only_sql(sql: str) -> str:
    """Validate that `sql` is a single read-only SELECT or WITH statement.

    Blocks DDL/DML/PRAGMA/ATTACH keywords and statement chaining via semicolons.
    Returns the cleaned SQL string (without trailing semicolon) when valid.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise SQLGuardrailError("SQL query is empty.")

    cleaned = sql.strip()
    sanitized = _strip_comments_and_strings(cleaned).strip()

    # Allow at most one trailing semicolon, and reject any embedded semicolons.
    if sanitized.endswith(";"):
        sanitized = sanitized[:-1].strip()
        if cleaned.endswith(";"):
            cleaned = cleaned[:-1].strip()

    if ";" in sanitized:
        raise SQLGuardrailError(
            "Guardrail blocked query: multiple SQL statements or semicolons are not allowed."
        )

    tokens = re.findall(r"\b[A-Z_]+\b", sanitized.upper())
    if not tokens:
        raise SQLGuardrailError("Guardrail blocked query: no valid SQL statement found.")

    if tokens[0] not in {"SELECT", "WITH"}:
        raise SQLGuardrailError(
            f"Guardrail blocked query: only SELECT or WITH queries are permitted (got '{tokens[0]}')."
        )

    for token in tokens:
        if token in FORBIDDEN_KEYWORDS:
            raise SQLGuardrailError(
                f"Guardrail blocked query: forbidden keyword '{token}' is not allowed."
            )

    return cleaned


def get_schema_ddl(db_path: str | Path = DEFAULT_DB_PATH) -> str:
    """Return exact table names and CREATE TABLE DDL statements from SQLite."""
    conn = get_readonly_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
        if not rows:
            return "No user tables found in database."

        sections = [f"-- Table: {row['name']}\n{row['sql'].strip()};" for row in rows if row["sql"]]
        return "\n\n".join(sections)
    finally:
        conn.close()


def get_schema_dict(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, list[dict[str, Any]]]:
    """Return structured metadata of tables and their columns for API/UI consumption."""
    conn = get_readonly_connection(db_path)
    try:
        table_rows = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()

        schema: dict[str, list[dict[str, Any]]] = {}
        for t_row in table_rows:
            table_name = t_row["name"]
            # Quote validated table identifier from sqlite_master before inspecting columns.
            safe_ident = table_name.replace('"', '""')
            col_rows = conn.execute(f'PRAGMA table_info("{safe_ident}")').fetchall()
            schema[table_name] = [
                {
                    "name": col["name"],
                    "type": col["type"],
                    "notnull": bool(col["notnull"]),
                    "primary_key": bool(col["pk"]),
                }
                for col in col_rows
            ]
        return schema
    finally:
        conn.close()


def execute_readonly_sql(
    sql: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    max_rows: int = MAX_ROWS,
) -> tuple[list[str], list[list[Any]]]:
    """Validate and execute a read-only SQLite query, capping results at `max_rows` (200)."""
    validated_sql = validate_read_only_sql(sql)
    conn = get_readonly_connection(db_path)
    try:
        cursor = conn.execute(validated_sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        raw_rows = cursor.fetchmany(max_rows)
        rows = [list(row) for row in raw_rows]
        return columns, rows
    finally:
        conn.close()
