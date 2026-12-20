"""Unit and integration tests for database setup, guardrails, LangGraph retry loop, and FastAPI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api
from agent import build_agent_graph, suggest_questions
from dataset_manager import ingest_uploaded_files, resolve_dataset_path
from db_init import init_db
from db_utils import (
    MAX_ROWS,
    SQLGuardrailError,
    execute_readonly_sql,
    get_schema_ddl,
    get_schema_dict,
    validate_read_only_sql,
)


@dataclass
class _MockResponse:
    content: str


class _ScriptedLLM:
    """Deterministic mock LLM that returns scripted responses in sequence."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    def invoke(self, _messages) -> _MockResponse:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return _MockResponse(content=self._responses[idx])


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_business.db"
    init_db(db_path=db_file, seed=42)
    return db_file


def test_db_init_seeds_all_tables(temp_db: Path) -> None:
    schema = get_schema_dict(temp_db)
    assert set(schema.keys()) == {"customers", "products", "orders", "order_items"}

    _, cust_count = execute_readonly_sql("SELECT COUNT(*) FROM customers", db_path=temp_db)
    _, prod_count = execute_readonly_sql("SELECT COUNT(*) FROM products", db_path=temp_db)
    _, order_count = execute_readonly_sql("SELECT COUNT(*) FROM orders", db_path=temp_db)
    _, item_count = execute_readonly_sql("SELECT COUNT(*) FROM order_items", db_path=temp_db)

    assert cust_count[0][0] == 20
    assert prod_count[0][0] == 16
    assert order_count[0][0] == 50
    assert item_count[0][0] >= 50


def test_schema_ddl_contains_create_statements(temp_db: Path) -> None:
    ddl = get_schema_ddl(temp_db)
    for table in ("customers", "products", "orders", "order_items"):
        assert f"CREATE TABLE {table}" in ddl


@pytest.mark.parametrize(
    "valid_sql",
    [
        "SELECT * FROM customers",
        "SELECT name, region FROM customers WHERE region = 'North America';",
        "WITH top_c AS (SELECT customer_id, SUM(total_amount) AS spend FROM orders GROUP BY customer_id) SELECT * FROM top_c LIMIT 5",
        "SELECT * FROM customers WHERE name = 'Delete; Drop'",
    ],
)
def test_validate_read_only_sql_allows_safe_queries(valid_sql: str) -> None:
    cleaned = validate_read_only_sql(valid_sql)
    assert cleaned


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DELETE FROM customers",
        "DROP TABLE orders",
        "UPDATE products SET unit_price = 0",
        "INSERT INTO customers VALUES (99, 'x', 'x@x.com', 'US', 'SMB', '2025-01-01')",
        "ALTER TABLE orders ADD COLUMN note TEXT",
        "ATTACH DATABASE 'evil.db' AS evil",
        "PRAGMA table_info(customers)",
        "SELECT * FROM customers; DROP TABLE orders;",
        "SELECT * FROM customers; SELECT * FROM products",
        "   ",
    ],
)
def test_validate_read_only_sql_blocks_unsafe_queries(unsafe_sql: str) -> None:
    with pytest.raises(SQLGuardrailError):
        validate_read_only_sql(unsafe_sql)


def test_execute_readonly_sql_caps_rows_at_200(temp_db: Path) -> None:
    # Recursive CTE generating 250 rows to verify MAX_ROWS=200 cap
    sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 250) "
        "SELECT x FROM cnt"
    )
    cols, rows = execute_readonly_sql(sql, db_path=temp_db)
    assert cols == ["x"]
    assert len(rows) == MAX_ROWS == 200


def test_langgraph_self_corrects_after_sql_error(temp_db: Path) -> None:
    # 1st SQL has a bad column -> execute_sql fails (retries=1) -> 2nd SQL succeeds -> summarize
    mock_llm = _ScriptedLLM(
        responses=[
            "SELECT nonexistent_col FROM customers",
            "```sql\nSELECT COUNT(*) AS customer_count FROM customers\n```",
            "There are 20 customers in the database.",
        ]
    )
    graph = build_agent_graph(db_path=temp_db, llm=mock_llm)
    result = graph.invoke(
        {
            "question": "How many customers are there?",
            "schema": "",
            "sql_query": "",
            "error": None,
            "results": [],
            "columns": [],
            "retries": 0,
            "final_answer": "",
            "steps": [],
        }
    )

    assert result["retries"] == 1
    assert result["error"] is None
    assert result["columns"] == ["customer_count"]
    assert result["results"] == [[20]]
    assert "20" in result["final_answer"]


def test_langgraph_stops_after_max_retries_on_guardrail_block(temp_db: Path) -> None:
    mock_llm = _ScriptedLLM(
        responses=[
            "DELETE FROM customers",
            "DROP TABLE customers",
            "DELETE FROM orders",
        ]
    )
    graph = build_agent_graph(db_path=temp_db, llm=mock_llm)
    result = graph.invoke(
        {
            "question": "Delete all customers",
            "schema": "",
            "sql_query": "",
            "error": None,
            "results": [],
            "columns": [],
            "retries": 0,
            "final_answer": "",
            "steps": [],
        }
    )

    assert result["retries"] == 2
    assert result["error"] is not None
    assert "Guardrail blocked" in result["error"]
    assert "read-only" in result["final_answer"].lower()


def test_fastapi_endpoints(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "DEFAULT_DB_PATH", temp_db)

    def _fake_run(question: str, db_path=temp_db):
        return {
            "question": question,
            "schema": "",
            "sql_query": "SELECT COUNT(*) AS total FROM customers",
            "error": None,
            "results": [[20]],
            "columns": ["total"],
            "retries": 0,
            "final_answer": "There are 20 customers.",
            "steps": ["Inspected SQLite database schema.", "Executed SQL query safely (returned 1 row(s))."],
        }

    monkeypatch.setattr(api, "run_analyst_agent", _fake_run)
    client = TestClient(api.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    schema = client.get("/schema")
    assert schema.status_code == 200
    assert "customers" in schema.json()["tables"]

    ask = client.post("/ask", json={"question": "How many customers?"})
    assert ask.status_code == 200
    payload = ask.json()
    assert payload["columns"] == ["total"]
    assert payload["rows"] == [[20]]
    assert payload["retries"] == 0
    assert payload["final_answer"] == "There are 20 customers."


def test_ingest_uploaded_csv_and_query_readonly(tmp_path: Path) -> None:
    csv_bytes = b"Product Name,Order,Revenue ($)\nLaptop,1,1200.5\nMouse,2,45.0\n"
    datasets_dir = tmp_path / "datasets"
    result = ingest_uploaded_files(
        files=[("2025 Sales Data.csv", csv_bytes)],
        dataset_name="Sales 2025",
        datasets_dir=datasets_dir,
    )

    dataset_id = result["dataset_id"]
    assert dataset_id.startswith("sales_2025_")
    assert result["tables"] == {"tbl_2025_sales_data": 2}

    db_path = resolve_dataset_path(dataset_id, datasets_dir=datasets_dir)
    cols, rows = execute_readonly_sql(
        "SELECT product_name, order_col, revenue FROM tbl_2025_sales_data ORDER BY revenue DESC",
        db_path=db_path,
    )
    assert cols == ["product_name", "order_col", "revenue"]
    assert rows[0] == ["Laptop", 1, 1200.5]


def test_suggest_questions_uses_schema_and_parses_json(temp_db: Path) -> None:
    mock_llm = _ScriptedLLM(
        responses=[
            '["What is total revenue by region?", "Which product category sells best?", "How many orders are cancelled?"]'
        ]
    )
    questions = suggest_questions(db_path=temp_db, num_questions=3, llm=mock_llm)
    assert len(questions) == 3
    assert questions[0] == "What is total revenue by region?"


def test_fastapi_upload_and_suggestions_endpoints(
    temp_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets_dir = tmp_path / "datasets"
    monkeypatch.setattr(api, "DEFAULT_DB_PATH", temp_db)
    monkeypatch.setattr(api, "DATASETS_DIR", datasets_dir)
    monkeypatch.setattr(
        api,
        "suggest_questions",
        lambda db_path, num_questions=5, exclude_questions=None: [
            "What is the total revenue by department?",
            "Which department has the highest average spend?",
        ][:num_questions],
    )

    client = TestClient(api.app)

    upload_resp = client.post(
        "/upload",
        files=[("files", ("expenses.csv", b"department,amount\nEngineering,500\nSales,300\n", "text/csv"))],
        data={"dataset_name": "q1_expenses", "num_suggestions": "2"},
    )
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    dataset_id = upload_data["dataset_id"]
    assert upload_data["tables"] == {"expenses": 2}
    assert len(upload_data["suggestions"]) == 2

    datasets_resp = client.get("/datasets")
    assert datasets_resp.status_code == 200
    ids = [d["dataset_id"] for d in datasets_resp.json()["datasets"]]
    assert "default" in ids and dataset_id in ids

    schema_resp = client.get("/schema", params={"dataset_id": dataset_id})
    assert schema_resp.status_code == 200
    assert "expenses" in schema_resp.json()["tables"]

    sugg_resp = client.post(
        "/suggestions",
        json={"dataset_id": dataset_id, "count": 2, "exclude_questions": []},
    )
    assert sugg_resp.status_code == 200
    assert len(sugg_resp.json()["questions"]) == 2


def test_rate_limit_automatically_falls_back_to_flash_lite(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agent as agent_mod

    class _RateLimitedLLM:
        def invoke(self, _messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    fallback_llm = _ScriptedLLM(
        responses=['["How many customers are in each region?", "What is total revenue?"]']
    )

    def _fake_get_llm(model_name: str | None = None):
        if model_name == "gemini-3.8-flash":
            return _RateLimitedLLM()
        return fallback_llm

    monkeypatch.setattr(agent_mod, "get_llm", _fake_get_llm)
    qs = suggest_questions(db_path=temp_db, num_questions=2, model_name="gemini-3.8-flash")
    assert len(qs) == 2
    assert qs[0] == "How many customers are in each region?"
