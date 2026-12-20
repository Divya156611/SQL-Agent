# Self-Correcting Text-to-SQL Data Analyst Agent

A modular, production-inspired **Text-to-SQL Data Analyst Agent** built with **LangGraph**, **Google Gemini**, **SQLite (strict read-only mode)**, **FastAPI**, **Streamlit**, and **`uv`**.

Users ask plain-English business questions about a local e-commerce database (`business.db`). A 4-node LangGraph workflow inspects the SQLite schema, generates a read-only `SELECT` query with Gemini, validates it through SQL safety guardrails, automatically self-corrects SQL errors (up to 2 retries), and summarizes the results into a concise business insight.

---

## Architecture

```mermaid
flowchart LR
    START((Start)) --> A[inspect_schema]
    A --> B[generate_sql]
    B --> C[execute_sql]
    C -->|error AND retries < 2| B
    C -->|success OR retries >= 2| D[summarize_answer]
    D --> END((End))
```

### Key Components
- **`db_init.py`**: Creates `business.db` with 4 relational tables (`customers`, `products`, `orders`, `order_items`) and seeds 180 realistic sample rows (20 customers, 16 products, 50 orders, 94 order items).
- **`dataset_manager.py`**: Ingests user-uploaded CSV, TSV, JSON, Excel (`.xlsx`/`.xls`), or SQLite (`.db`/`.sqlite`) files into isolated SQLite datasets under `datasets/`.
- **`db_utils.py`**:
  - Schema inspection (`get_schema_ddl`, `get_schema_dict`)
  - Strict read-only SQLite URI connection (`file:business.db?mode=ro` / read-only URI for uploaded datasets)
  - SQL guardrail (`validate_read_only_sql`) allowing only a single `SELECT` or `WITH` statement, rejecting semicolons/statement chaining and DDL/DML keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `PRAGMA`, etc.)
  - Result capping at 200 rows max
- **`agent.py`**: 4-node LangGraph `StateGraph` (`inspect_schema` → `generate_sql` → `execute_sql` → `summarize_answer`) with conditional self-correction retries, plus `suggest_questions()` to generate fresh dataset-specific random questions.
- **`api.py`**: FastAPI service exposing `GET /health`, `GET /datasets`, `GET /schema`, `POST /upload`, `POST /suggestions`, and `POST /ask`.
- **`app.py`**: Interactive Streamlit UI with file upload (CSV/Excel/JSON/SQLite), dataset switcher, AI random question suggestions, live schema viewer, answer card, expandable SQL query, execution trace badges, and interactive `pandas` dataframe.
- **`eval.py`**: Evaluation harness with 12 analytical questions + 3 malicious/prompt-injection tests.

---

## 1. Setup & Installation (`uv`)

### Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) installed
- A Google Gemini API key ([Google AI Studio](https://aistudio.google.com/))

### Install Dependencies

```powershell
uv sync
```

> **Windows / OneDrive tip:** If your project is inside a OneDrive-synced folder and `uv` reports a hardlink error (`os error 396`), run:
> ```powershell
> uv sync --link-mode=copy
> ```

### Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
SQLITE_DB_PATH=business.db
API_BASE_URL=http://127.0.0.1:8000
```

---

## 2. Initialize the SQLite Database

Generate and seed `business.db`:

```powershell
uv run python db_init.py
```

---

## 3. Run the FastAPI Backend

Start the API server on `http://127.0.0.1:8000`:

```powershell
uv run uvicorn api:app --reload
```

Available endpoints:
- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/schema`
- `POST http://127.0.0.1:8000/ask` with JSON body `{"question": "What is the total revenue by product category?"}`

---

## 4. Run the Streamlit UI

In a second terminal (while FastAPI is running):

```powershell
uv run streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## 5. Run the Evaluation Script

Run the 15-question benchmark (12 analytical + 3 prompt-injection/malicious queries):

```powershell
uv run python eval.py
```

Or evaluate through the running FastAPI server:

```powershell
uv run python eval.py --api http://127.0.0.1:8000
```

---

## 6. Run Unit & Guardrail Tests

Run the automated test suite (no Gemini API key required):

```powershell
uv run pytest -v
```
