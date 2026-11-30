"""SQL Safety Validator and Read-Only DuckDB Executor."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple
import duckdb
import pandas as pd


FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL)\b",
    re.IGNORECASE,
)


def clean_sql(raw_sql: str) -> str:
    """Strip markdown code fences and whitespace from LLM-generated SQL."""
    cleaned = raw_sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip().rstrip(";") + ";"


def validate_sql(sql: str) -> Tuple[bool, str]:
    """Ensure SQL is a single read-only SELECT/WITH query with no dangerous operations."""
    if not sql or not sql.strip():
        return False, "Empty SQL query."

    stripped = sql.strip()
    # Disallow multiple statements (semicolon followed by non-whitespace)
    without_trailing = stripped.rstrip(";").strip()
    if ";" in without_trailing:
        return False, "Multi-statement SQL is blocked for security."

    if not re.match(r"^(SELECT|WITH)\b", without_trailing, re.IGNORECASE):
        return False, "Only SELECT or WITH (CTE) read-only queries are allowed."

    match = FORBIDDEN_KEYWORDS.search(without_trailing)
    if match:
        return False, f"Forbidden SQL keyword detected: {match.group(1).upper()}"

    return True, "Valid read-only SQL."


def execute_safe_sql(
    sql: str,
    db_path: Path,
    max_rows: int = 500,
) -> Tuple[bool, pd.DataFrame | None, str]:
    """Validate and execute SQL against DuckDB in read-only mode."""
    cleaned = clean_sql(sql)
    is_valid, reason = validate_sql(cleaned)
    if not is_valid:
        return False, None, reason

    try:
        con = duckdb.connect(str(db_path), read_only=True)
        df = con.execute(cleaned).fetchdf()
        con.close()
        if len(df) > max_rows:
            df = df.head(max_rows)
        return True, df, "OK"
    except Exception as exc:
        return False, None, f"DuckDB execution error: {exc}"
