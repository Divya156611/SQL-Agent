"""Streamlit UI for the Self-Correcting Text-to-SQL Data Analyst Agent."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

MODEL_OPTIONS = [
    ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite (Fast ~1s)"),
    ("gemini-3.8-flash", "gemini-3.8-flash (Deep Reasoning, slower)"),
]

DEFAULT_SAMPLE_QUESTIONS = [
    "What is the total revenue by product category?",
    "Who are the top 5 customers by total spending?",
    "Show monthly revenue and order count for completed and shipped orders.",
    "Which shipping region has the highest average order value?",
    "What are the top 5 best-selling products by quantity sold?",
]


@st.cache_resource
def get_http_session() -> requests.Session:
    """Reuse a persistent HTTP session for fast keep-alive API calls."""
    return requests.Session()


@st.cache_data(ttl=60)
def fetch_datasets(api_url: str) -> list[dict[str, Any]]:
    """Fetch available datasets (default + uploaded) from FastAPI `/datasets`."""
    response = get_http_session().get(f"{api_url}/datasets", timeout=5)
    response.raise_for_status()
    return response.json().get("datasets", [])


@st.cache_data(ttl=60)
def fetch_schema(api_url: str, dataset_id: str) -> dict[str, Any]:
    """Fetch database tables and columns from the FastAPI `/schema` endpoint."""
    response = get_http_session().get(
        f"{api_url}/schema",
        params={"dataset_id": dataset_id},
        timeout=5,
    )
    response.raise_for_status()
    return response.json()


def upload_files_to_api(
    api_url: str,
    uploaded_files: list[Any],
    dataset_name: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Upload user files to FastAPI `/upload` and receive dataset_id + AI question suggestions."""
    multipart = [
        ("files", (uf.name, uf.getvalue(), uf.type or "application/octet-stream"))
        for uf in uploaded_files
    ]
    data: dict[str, Any] = {"num_suggestions": "5"}
    if dataset_name and dataset_name.strip():
        data["dataset_name"] = dataset_name.strip()
    if model:
        data["model"] = model

    response = get_http_session().post(
        f"{api_url}/upload",
        files=multipart,
        data=data,
        timeout=90,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Upload error ({response.status_code}): {detail}")
    return response.json()


def fetch_random_suggestions(
    api_url: str,
    dataset_id: str,
    exclude_questions: list[str],
    count: int = 5,
    model: str | None = None,
) -> list[str]:
    """Request fresh AI-generated random questions tailored to `dataset_id`."""
    payload: dict[str, Any] = {
        "dataset_id": dataset_id,
        "count": count,
        "exclude_questions": exclude_questions,
    }
    if model:
        payload["model"] = model

    response = get_http_session().post(
        f"{api_url}/suggestions",
        json=payload,
        timeout=90,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Suggestion error ({response.status_code}): {detail}")
    return response.json().get("questions", [])


def call_ask_api(
    api_url: str,
    question: str,
    dataset_id: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Send a business question, dataset_id, and model choice to FastAPI `/ask`."""
    payload: dict[str, Any] = {"question": question, "dataset_id": dataset_id}
    if model:
        payload["model"] = model

    response = get_http_session().post(
        f"{api_url}/ask",
        json=payload,
        timeout=90,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API error ({response.status_code}): {detail}")
    return response.json()


def main() -> None:
    st.set_page_config(
        page_title="Text-to-SQL Data Analyst Agent",
        page_icon="📊",
        layout="wide",
    )

    if "active_dataset_id" not in st.session_state:
        st.session_state["active_dataset_id"] = "default"
    if "suggestions_by_dataset" not in st.session_state:
        st.session_state["suggestions_by_dataset"] = {"default": list(DEFAULT_SAMPLE_QUESTIONS)}
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = DEFAULT_SAMPLE_QUESTIONS[0]
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "run_pending" not in st.session_state:
        st.session_state["run_pending"] = False
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = MODEL_OPTIONS[0][0]

    # Sidebar: Model, Dataset Selection, File Upload, AI Random Questions, and Schema
    with st.sidebar:
        st.header("0. Model Speed")
        model_ids = [m[0] for m in MODEL_OPTIONS]
        model_labels = dict(MODEL_OPTIONS)
        selected_model = st.selectbox(
            "Gemini Model",
            options=model_ids,
            index=model_ids.index(st.session_state["selected_model"]),
            format_func=lambda m: model_labels.get(m, m),
            help="gemini-3.5-flash-lite is ~20x faster (~1s) with higher free-tier quota than gemini-3.8-flash.",
        )
        st.session_state["selected_model"] = selected_model

        st.divider()
        st.header("1. Dataset")
        try:
            available_datasets = fetch_datasets(API_BASE_URL)
        except Exception:
            available_datasets = [{"dataset_id": "default", "label": "Default E-Commerce (business.db)", "tables": []}]

        dataset_ids = [d["dataset_id"] for d in available_datasets] or ["default"]
        dataset_labels = {d["dataset_id"]: d["label"] for d in available_datasets}

        if st.session_state["active_dataset_id"] not in dataset_ids:
            st.session_state["active_dataset_id"] = dataset_ids[0]

        selected_id = st.selectbox(
            "Active Dataset",
            options=dataset_ids,
            index=dataset_ids.index(st.session_state["active_dataset_id"]),
            format_func=lambda did: dataset_labels.get(did, did),
        )
        if selected_id != st.session_state["active_dataset_id"]:
            st.session_state["active_dataset_id"] = selected_id
            st.session_state["last_result"] = None
            if selected_id not in st.session_state["suggestions_by_dataset"]:
                try:
                    with st.spinner("Generating questions for selected dataset..."):
                        st.session_state["suggestions_by_dataset"][selected_id] = fetch_random_suggestions(
                            API_BASE_URL,
                            selected_id,
                            [],
                            model=selected_model,
                        )
                except Exception:
                    st.session_state["suggestions_by_dataset"][selected_id] = []
            first_qs = st.session_state["suggestions_by_dataset"].get(selected_id, [])
            st.session_state["question_input"] = first_qs[0] if first_qs else ""
            st.rerun()

        with st.expander("Upload Data Files (CSV / Excel / JSON / SQLite)", expanded=False):
            uploaded_files = st.file_uploader(
                "Choose one or more files",
                type=["csv", "tsv", "json", "xlsx", "xls", "db", "sqlite", "sqlite3"],
                accept_multiple_files=True,
                help="Upload multiple CSV/Excel/JSON files to query across them as tables, or a single SQLite .db file.",
            )
            custom_name = st.text_input("Optional dataset name", placeholder="e.g., q4_sales")
            if st.button("Upload & Generate Questions", use_container_width=True, disabled=not uploaded_files):
                with st.spinner("Ingesting files and generating suggested questions..."):
                    try:
                        upload_res = upload_files_to_api(
                            API_BASE_URL,
                            uploaded_files,
                            custom_name,
                            model=selected_model,
                        )
                        new_id = upload_res["dataset_id"]
                        suggestions = upload_res.get("suggestions") or []
                        st.session_state["active_dataset_id"] = new_id
                        st.session_state["suggestions_by_dataset"][new_id] = suggestions
                        st.session_state["last_result"] = None
                        st.session_state["question_input"] = suggestions[0] if suggestions else ""
                        fetch_datasets.clear()
                        fetch_schema.clear()
                        st.success(f"Loaded `{new_id}` ({len(upload_res['tables'])} table(s)).")
                        if upload_res.get("suggestion_error"):
                            st.warning(f"Dataset loaded, but question suggestions failed: {upload_res['suggestion_error']}")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        active_dataset_id = st.session_state["active_dataset_id"]

        st.divider()
        st.header("2. Suggested Questions")
        current_suggestions = st.session_state["suggestions_by_dataset"].get(active_dataset_id, [])

        if st.button("🎲 Suggest Random Questions", use_container_width=True):
            with st.spinner("Asking AI for fresh questions from your dataset..."):
                try:
                    fresh_qs = fetch_random_suggestions(
                        API_BASE_URL,
                        active_dataset_id,
                        exclude_questions=current_suggestions,
                        count=5,
                        model=selected_model,
                    )
                    if fresh_qs:
                        st.session_state["suggestions_by_dataset"][active_dataset_id] = fresh_qs
                        current_suggestions = fresh_qs
                except Exception as exc:
                    st.error(str(exc))

        if current_suggestions:
            st.caption("Click any suggested question to run it:")
            for idx, sample in enumerate(current_suggestions):
                if st.button(sample, key=f"sample_q_{active_dataset_id}_{idx}", use_container_width=True):
                    st.session_state["question_input"] = sample
                    st.session_state["run_pending"] = True
        else:
            st.info("Click 'Suggest Random Questions' to generate tailored questions for this dataset.")

        st.divider()
        st.header("3. Database Tables")
        try:
            schema_data = fetch_schema(API_BASE_URL, active_dataset_id)
            tables: dict[str, list[dict[str, Any]]] = schema_data.get("tables", {})
            for table_name, cols in tables.items():
                with st.expander(f"`{table_name}` ({len(cols)} cols)", expanded=False):
                    for col in cols:
                        pk_tag = " PK" if col.get("primary_key") else ""
                        st.markdown(f"- `{col['name']}` ({col['type']}{pk_tag})")
        except Exception as exc:
            st.warning(f"Schema unavailable. Ensure FastAPI is running at `{API_BASE_URL}`.\n\n{exc}")

    # Main Panel
    st.title("📊 Self-Correcting Text-to-SQL Data Analyst")
    active_label = dataset_labels.get(active_dataset_id, active_dataset_id)
    st.caption(
        f"Active Dataset: **{active_label}** · Model: **{selected_model}** · "
        "Ask plain-English questions or upload your own CSV / Excel / JSON / SQLite dataset in the sidebar."
    )

    with st.form("ask_form", clear_on_submit=False):
        col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
        with col_input:
            question = st.text_input(
                "Ask a business question",
                key="question_input",
                placeholder="e.g., What are the top categories by total value?",
            )
        with col_btn:
            ask_clicked = st.form_submit_button("Ask Analyst", type="primary", use_container_width=True)

    should_run = ask_clicked or st.session_state.pop("run_pending", False)
    if should_run:
        if not question.strip():
            st.warning("Please enter a question before clicking Ask Analyst.")
        else:
            with st.spinner("Inspecting schema, generating SQL, and summarizing results..."):
                try:
                    st.session_state["last_result"] = call_ask_api(
                        API_BASE_URL,
                        question.strip(),
                        active_dataset_id,
                        model=selected_model,
                    )
                except Exception as exc:
                    st.error(str(exc))

    result = st.session_state.get("last_result")
    if result:
        retries = result.get("retries", 0)
        steps = result.get("steps", [])
        blocked = result.get("blocked", False)
        sql_query = result.get("sql_query", "")
        columns = result.get("columns", [])
        rows = result.get("rows", [])
        final_answer = result.get("final_answer", "")

        # Status / badge row
        badge_cols = st.columns([1, 1, 2])
        with badge_cols[0]:
            st.metric("Retries", retries)
        with badge_cols[1]:
            st.metric("Execution Steps", len(steps))
        with badge_cols[2]:
            status_label = "🛡️ Guardrail Blocked" if blocked else ("✅ Completed" if not result.get("error") else "⚠️ Error")
            st.metric("Status", status_label)

        # Plain-English Answer Card
        st.subheader("Business Insight")
        with st.container(border=True):
            if blocked:
                st.warning(final_answer)
            elif result.get("error"):
                st.error(final_answer)
            else:
                st.markdown(final_answer)

        # Expandable Executed SQL Query
        with st.expander("Executed SQL Query", expanded=False):
            if sql_query:
                st.code(sql_query, language="sql")
            else:
                st.write("No SQL query generated.")

        # Expandable Execution Trace
        with st.expander("Agent Execution Steps", expanded=False):
            for idx, step in enumerate(steps, start=1):
                st.markdown(f"{idx}. {step}")

        # Interactive Pandas DataFrame
        st.subheader("Query Results")
        if columns and rows:
            df = pd.DataFrame(rows, columns=columns)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"Showing {len(df)} row(s) (capped at 200 rows max).")
        elif columns and not rows:
            st.info("Query executed successfully, but returned 0 rows.")
        else:
            st.info("No tabular results returned for this request.")


if __name__ == "__main__":
    main()
