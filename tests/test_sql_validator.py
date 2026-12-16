"""Unit tests for SQL safety validation and DuckDB read-only execution on UCI Online Retail."""

import pytest

from src.copilot import SQLRAGCopilot
from src.data_pipeline import DB_PATH, build_retail_warehouse, load_uploaded_file_to_duckdb
from src.rag_retriever import build_docs_from_duckdb
from src.sql_validator import clean_sql, validate_sql, execute_safe_sql


@pytest.fixture(scope="session", autouse=True)
def ensure_db():
    if not DB_PATH.exists():
        build_retail_warehouse(db_path=DB_PATH)


def test_clean_sql_strips_markdown():
    raw = "```sql\nSELECT COUNT(*) FROM orders\n```"
    assert clean_sql(raw) == "SELECT COUNT(*) FROM orders;"


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE orders;",
        "DELETE FROM customers WHERE customer_id = 1;",
        "UPDATE products SET avg_unit_price = 0;",
        "SELECT * FROM orders; DROP TABLE orders;",
        "ATTACH 'evil.db' AS evil;",
        "SELECT * FROM read_csv('/etc/passwd');",
        "SELECT * FROM read_text('.env');",
        "",
    ],
)
def test_validate_sql_blocks_unsafe_queries(bad_sql: str):
    ok, _ = validate_sql(bad_sql)
    assert not ok


def test_validate_sql_allows_select_and_cte():
    ok1, _ = validate_sql("SELECT COUNT(*) FROM orders;")
    ok2, _ = validate_sql("WITH cte AS (SELECT * FROM orders) SELECT COUNT(*) FROM cte;")
    assert ok1 and ok2


def test_execute_safe_sql_cannot_read_local_files(tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("api_key\nabc123\n")
    ok, df, _ = execute_safe_sql(f"SELECT * FROM '{secret.as_posix()}';", DB_PATH)
    assert not ok
    assert df is None


def test_execute_safe_sql_returns_dataframe():
    ok, df, msg = execute_safe_sql(
        "SELECT country, COUNT(*) AS cnt FROM orders GROUP BY 1 ORDER BY cnt DESC LIMIT 5;",
        DB_PATH,
    )
    assert ok, msg
    assert df is not None
    assert len(df) == 5


def test_custom_csv_upload_dynamic_rag_and_query(tmp_path):
    csv_bytes = b"Region Name,Sales ($),Units Sold\nNorth,1200.5,10\nSouth,850.0,7\nNorth,400.0,3\n"
    custom_db = tmp_path / "custom.duckdb"
    tbl, df = load_uploaded_file_to_duckdb(csv_bytes, "My Sales Report.csv", custom_db)

    assert tbl == "my_sales_report"
    assert list(df.columns) == ["region_name", "sales", "units_sold"]

    docs = build_docs_from_duckdb(custom_db)
    assert any(d.doc_id == "schema_my_sales_report" for d in docs)

    copilot = SQLRAGCopilot(db_path=custom_db, docs=docs, custom_table=tbl)
    res = copilot.ask("Summarize sales by region_name", top_k=2)
    assert res.success
    assert res.df is not None
    assert len(res.df) == 2


def test_custom_xlsx_upload(tmp_path):
    import io
    import pandas as pd

    buf = io.BytesIO()
    pd.DataFrame({"Category": ["A", "B"], "Revenue": [100.0, 250.0]}).to_excel(buf, index=False, engine="openpyxl")
    custom_db = tmp_path / "excel.duckdb"
    tbl, df = load_uploaded_file_to_duckdb(buf.getvalue(), "Report (1).xlsx", custom_db)
    assert tbl == "report_1"
    assert len(df) == 2

