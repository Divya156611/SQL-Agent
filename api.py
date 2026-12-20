"""FastAPI backend exposing health, dataset upload, schema inspection, question suggestions, and Text-to-SQL."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from agent import DEFAULT_GEMINI_MODEL, _is_rate_limit_error, run_analyst_agent, suggest_questions
from dataset_manager import (
    DEFAULT_DATASET_ID,
    DATASETS_DIR,
    ingest_uploaded_files,
    list_datasets,
    resolve_dataset_path,
)
from db_utils import DEFAULT_DB_PATH, get_schema_ddl, get_schema_dict

load_dotenv(override=True)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per file

app = FastAPI(
    title="Self-Correcting Text-to-SQL Data Analyst API",
    description="LangGraph + Gemini + SQLite read-only business analyst service.",
    version="0.2.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Plain-English business question")
    dataset_id: str = Field(
        default=DEFAULT_DATASET_ID,
        description="Target dataset ID ('default' for business.db, or an uploaded dataset ID).",
    )
    model: str | None = Field(default=None, description="Optional Gemini model override")


class AskResponse(BaseModel):
    sql_query: str
    columns: list[str]
    rows: list[list[Any]]
    final_answer: str
    retries: int
    steps: list[str]
    blocked: bool = False
    error: str | None = None


class SuggestionRequest(BaseModel):
    dataset_id: str = Field(default=DEFAULT_DATASET_ID)
    count: int = Field(default=5, ge=1, le=10)
    exclude_questions: list[str] = Field(default_factory=list)
    model: str | None = Field(default=None, description="Optional Gemini model override")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health and configuration check."""
    load_dotenv(override=True)
    return {
        "status": "ok",
        "database": str(DEFAULT_DB_PATH),
        "model": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    }


@app.get("/datasets")
def get_datasets() -> dict[str, Any]:
    """List the built-in database and any uploaded datasets."""
    return {
        "datasets": list_datasets(
            datasets_dir=DATASETS_DIR,
            default_db_path=DEFAULT_DB_PATH,
        )
    }


@app.get("/schema")
def read_schema(
    dataset_id: str = Query(default=DEFAULT_DATASET_ID, description="Dataset ID to inspect"),
) -> dict[str, Any]:
    """Return database tables, columns, and CREATE TABLE DDL for the chosen dataset."""
    try:
        db_path = resolve_dataset_path(
            dataset_id=dataset_id,
            datasets_dir=DATASETS_DIR,
            default_db_path=DEFAULT_DB_PATH,
        )
        tables = get_schema_dict(db_path)
        ddl = get_schema_ddl(db_path)
        return {"dataset_id": dataset_id, "tables": tables, "ddl": ddl}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404 if dataset_id != DEFAULT_DATASET_ID else 503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to inspect schema: {exc}") from exc


@app.post("/upload")
async def upload_dataset(
    files: list[UploadFile] = File(..., description="CSV, TSV, JSON, Excel, or SQLite files"),
    dataset_name: str | None = Form(default=None),
    num_suggestions: int = Form(default=5),
    model: str | None = Form(default=None),
) -> dict[str, Any]:
    """Upload one or more data files, convert to a read-only SQLite dataset, and suggest questions."""
    file_payloads: list[tuple[str, bytes]] = []
    for upload in files:
        filename = upload.filename or "uploaded.csv"
        content = await upload.read()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{filename}' exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )
        file_payloads.append((filename, content))

    try:
        ingested = ingest_uploaded_files(
            files=file_payloads,
            dataset_name=dataset_name,
            datasets_dir=DATASETS_DIR,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process uploaded files: {exc}") from exc

    db_path = resolve_dataset_path(
        dataset_id=ingested["dataset_id"],
        datasets_dir=DATASETS_DIR,
        default_db_path=DEFAULT_DB_PATH,
    )

    suggestions: list[str] = []
    suggestion_error: str | None = None
    try:
        sugg_kwargs: dict[str, Any] = {
            "db_path": db_path,
            "num_questions": max(1, min(num_suggestions, 10)),
        }
        if model:
            sugg_kwargs["model_name"] = model
        suggestions = suggest_questions(**sugg_kwargs)
    except Exception as exc:
        suggestion_error = str(exc)

    return {
        "dataset_id": ingested["dataset_id"],
        "tables": ingested["tables"],
        "schema": ingested["schema"],
        "suggestions": suggestions,
        "suggestion_error": suggestion_error,
    }


@app.post("/suggestions")
def generate_suggestions(payload: SuggestionRequest) -> dict[str, Any]:
    """Generate fresh random question suggestions tailored to the selected dataset."""
    try:
        db_path = resolve_dataset_path(
            dataset_id=payload.dataset_id,
            datasets_dir=DATASETS_DIR,
            default_db_path=DEFAULT_DB_PATH,
        )
        sugg_kwargs: dict[str, Any] = {
            "db_path": db_path,
            "num_questions": payload.count,
            "exclude_questions": payload.exclude_questions,
        }
        if payload.model:
            sugg_kwargs["model_name"] = payload.model
        questions = suggest_questions(**sugg_kwargs)
        return {"dataset_id": payload.dataset_id, "questions": questions}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        if _is_rate_limit_error(exc):
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit or daily free-tier quota exceeded. Switch to gemini-3.5-flash-lite or try again shortly.",
            ) from exc
        raise HTTPException(status_code=500, detail=f"Failed to generate suggestions: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask_analyst(payload: AskRequest) -> AskResponse:
    """Run the LangGraph Text-to-SQL agent for the submitted business question."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        db_path = resolve_dataset_path(
            dataset_id=payload.dataset_id,
            datasets_dir=DATASETS_DIR,
            default_db_path=DEFAULT_DB_PATH,
        )
        run_kwargs: dict[str, Any] = {"question": question, "db_path": db_path}
        if payload.model:
            run_kwargs["model_name"] = payload.model
        result = run_analyst_agent(**run_kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400 if "dataset" in str(exc).lower() else 500, detail=str(exc)) from exc
    except Exception as exc:
        if _is_rate_limit_error(exc):
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit or daily free-tier quota exceeded. Switch to gemini-3.5-flash-lite or try again shortly.",
            ) from exc
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    err = result.get("error")
    is_blocked = bool(err and ("Guardrail" in err or "BLOCKED" in result.get("sql_query", "").upper()))

    return AskResponse(
        sql_query=result.get("sql_query", ""),
        columns=result.get("columns", []),
        rows=result.get("results", []),
        final_answer=result.get("final_answer", ""),
        retries=result.get("retries", 0),
        steps=result.get("steps", []),
        blocked=is_blocked,
        error=err,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
