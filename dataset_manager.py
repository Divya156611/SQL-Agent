"""Manage built-in and user-uploaded datasets safely as local SQLite databases."""

from __future__ import annotations

import io
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from db_utils import DEFAULT_DB_PATH, get_readonly_connection, get_schema_dict

DATASETS_DIR = Path("datasets")
DEFAULT_DATASET_ID = "default"
SUPPORTED_TABULAR_EXTENSIONS = {".csv", ".tsv", ".json", ".xlsx", ".xls"}
SUPPORTED_SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}

SQL_RESERVED_WORDS = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "GROUP",
        "ORDER",
        "BY",
        "HAVING",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "ON",
        "AS",
        "TABLE",
        "INDEX",
        "CREATE",
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "VALUES",
        "LIMIT",
        "OFFSET",
        "UNION",
        "WITH",
    }
)


def sanitize_identifier(raw_name: str, fallback: str = "data", is_column: bool = False) -> str:
    """Convert a filename, sheet name, or column header into a safe SQLite identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        prefix = "col_" if is_column else "tbl_"
        cleaned = f"{prefix}{cleaned}"
    if cleaned.upper() in SQL_RESERVED_WORDS:
        cleaned = f"{cleaned}_col" if is_column else f"{cleaned}_tbl"
    return cleaned


def _dedupe_columns(columns: list[Any]) -> list[str]:
    """Sanitize and deduplicate DataFrame column names for SQLite compatibility."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, col in enumerate(columns):
        base = sanitize_identifier(str(col), fallback=f"col_{idx + 1}", is_column=True)
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.append(base if count == 0 else f"{base}_{count + 1}")
    return result


def resolve_dataset_path(
    dataset_id: str | None = None,
    datasets_dir: Path = DATASETS_DIR,
    default_db_path: str | Path = DEFAULT_DB_PATH,
) -> Path:
    """Resolve a validated `dataset_id` to its local SQLite file path."""
    if dataset_id is None or dataset_id.strip() in ("", DEFAULT_DATASET_ID):
        return Path(default_db_path)

    clean_id = dataset_id.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", clean_id):
        raise ValueError("Invalid dataset_id format.")

    base_dir = datasets_dir.resolve()
    candidate = (base_dir / f"{clean_id}.db").resolve()
    if candidate.parent != base_dir:
        raise ValueError("Invalid dataset path.")
    if not candidate.exists():
        raise FileNotFoundError(f"Uploaded dataset '{clean_id}' was not found.")
    return candidate


def _list_table_names(db_path: Path) -> list[str]:
    """Return user table names quickly from sqlite_master without running PRAGMA per table."""
    conn = get_readonly_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [row["name"] for row in rows]
    finally:
        conn.close()


def list_datasets(
    datasets_dir: Path = DATASETS_DIR,
    default_db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return metadata for the default database and all uploaded datasets."""
    items: list[dict[str, Any]] = []

    default_path = Path(default_db_path)
    if default_path.exists():
        items.append(
            {
                "dataset_id": DEFAULT_DATASET_ID,
                "label": "Default E-Commerce (business.db)",
                "tables": _list_table_names(default_path),
            }
        )

    if datasets_dir.exists():
        for db_file in sorted(datasets_dir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                items.append(
                    {
                        "dataset_id": db_file.stem,
                        "label": f"Uploaded: {db_file.stem}",
                        "tables": _list_table_names(db_file),
                    }
                )
            except Exception:
                continue

    return items


def ingest_uploaded_files(
    files: list[tuple[str, bytes]],
    dataset_name: str | None = None,
    datasets_dir: Path = DATASETS_DIR,
) -> dict[str, Any]:
    """Convert uploaded CSV/TSV/JSON/Excel or SQLite files into a queryable dataset.

    Multiple tabular files in a single upload become separate tables in one SQLite DB
    so users can ask JOIN questions across them.
    """
    if not files:
        raise ValueError("No files were provided.")

    datasets_dir.mkdir(parents=True, exist_ok=True)
    extensions = {Path(fname).suffix.lower() for fname, _ in files}

    sqlite_files = [ext for ext in extensions if ext in SUPPORTED_SQLITE_EXTENSIONS]
    tabular_files = [ext for ext in extensions if ext in SUPPORTED_TABULAR_EXTENSIONS]
    unsupported = extensions - SUPPORTED_SQLITE_EXTENSIONS - SUPPORTED_TABULAR_EXTENSIONS
    if unsupported:
        raise ValueError(
            f"Unsupported file type(s): {', '.join(sorted(unsupported))}. "
            "Supported formats: CSV, TSV, JSON, Excel (.xlsx/.xls), and SQLite (.db/.sqlite)."
        )

    if sqlite_files and (len(files) > 1 or tabular_files):
        raise ValueError("Upload either a single SQLite (.db/.sqlite) file OR one or more tabular files (CSV/Excel/JSON).")

    raw_label = dataset_name.strip() if dataset_name and dataset_name.strip() else Path(files[0][0]).stem
    slug = sanitize_identifier(raw_label, fallback="dataset")[:40]
    dataset_id = f"{slug}_{uuid.uuid4().hex[:6]}"
    target_db = (datasets_dir / f"{dataset_id}.db").resolve()

    if sqlite_files:
        _, raw_bytes = files[0]
        target_db.write_bytes(raw_bytes)
        try:
            schema = get_schema_dict(target_db)
            if not schema:
                raise ValueError("Uploaded SQLite database contains no user tables.")
        except Exception as exc:
            target_db.unlink(missing_ok=True)
            raise ValueError(f"Invalid SQLite database file: {exc}") from exc

        conn = sqlite3.connect(target_db)
        try:
            table_counts = {
                tbl: int(conn.execute(f'SELECT COUNT(*) FROM "{tbl.replace(chr(34), chr(34)*2)}"').fetchone()[0])
                for tbl in schema
            }
        finally:
            conn.close()

        return {
            "dataset_id": dataset_id,
            "tables": table_counts,
            "schema": schema,
        }

    # Tabular files: parse into DataFrames and write into the new SQLite database
    tables_written: dict[str, int] = {}
    used_table_names: set[str] = set()

    def _unique_table_name(base: str) -> str:
        candidate = base
        suffix = 2
        while candidate in used_table_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_table_names.add(candidate)
        return candidate

    conn = sqlite3.connect(target_db)
    try:
        for fname, content in files:
            path_obj = Path(fname)
            ext = path_obj.suffix.lower()
            stem_table = sanitize_identifier(path_obj.stem, fallback="uploaded_table")

            if ext == ".csv":
                df = pd.read_csv(io.BytesIO(content))
                frames = [(stem_table, df)]
            elif ext == ".tsv":
                df = pd.read_csv(io.BytesIO(content), sep="\t")
                frames = [(stem_table, df)]
            elif ext == ".json":
                df = pd.read_json(io.BytesIO(content))
                frames = [(stem_table, df)]
            elif ext in (".xlsx", ".xls"):
                sheets: dict[str, pd.DataFrame] = pd.read_excel(io.BytesIO(content), sheet_name=None)
                non_empty = [(s_name, s_df) for s_name, s_df in sheets.items() if not s_df.empty]
                if not non_empty:
                    raise ValueError(f"Excel file '{fname}' contains no non-empty sheets.")
                if len(non_empty) == 1:
                    frames = [(stem_table, non_empty[0][1])]
                else:
                    frames = [
                        (sanitize_identifier(f"{stem_table}_{s_name}", fallback=stem_table), s_df)
                        for s_name, s_df in non_empty
                    ]
            else:
                raise ValueError(f"Unsupported file extension: {ext}")

            for raw_tbl, df in frames:
                if df.empty and len(df.columns) == 0:
                    continue
                tbl_name = _unique_table_name(raw_tbl)
                clean_df = df.copy()
                clean_df.columns = _dedupe_columns(list(clean_df.columns))
                clean_df.to_sql(tbl_name, conn, if_exists="replace", index=False)
                tables_written[tbl_name] = int(len(clean_df))

        conn.commit()
    except Exception:
        conn.close()
        target_db.unlink(missing_ok=True)
        raise
    else:
        conn.close()

    if not tables_written:
        target_db.unlink(missing_ok=True)
        raise ValueError("No valid rows or columns were found in the uploaded file(s).")

    schema = get_schema_dict(target_db)
    return {
        "dataset_id": dataset_id,
        "tables": tables_written,
        "schema": schema,
    }
