"""Benchmark: checks that the copilot's answers to 20 KPI questions match hand-written "gold" SQL.

A question passes only when every column of the gold answer appears in the copilot's result with
the same values (same rows, same order). Returning *some* rows is not enough.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.copilot import SQLRAGCopilot  # noqa: E402
from src.data_pipeline import DB_PATH, build_retail_warehouse  # noqa: E402
from src.sql_validator import connect_read_only  # noqa: E402

COMPLETED = "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no WHERE NOT o.is_cancelled"

MONTHLY = f"SELECT DATE_TRUNC('month', o.invoice_date) AS m, ROUND(SUM(oi.line_revenue), 2) AS rev, COUNT(DISTINCT o.invoice_no) AS n {COMPLETED} GROUP BY 1 ORDER BY 1"
MONTHLY_2011 = f"SELECT DATE_TRUNC('month', o.invoice_date) AS m, ROUND(SUM(oi.line_revenue), 2) AS rev, COUNT(DISTINCT o.invoice_no) AS n {COMPLETED} AND YEAR(o.invoice_date) = 2011 GROUP BY 1 ORDER BY 1"
TOP_COUNTRIES = f"SELECT o.country, ROUND(SUM(oi.line_revenue), 2) AS rev {COMPLETED} GROUP BY 1 ORDER BY rev DESC LIMIT 10"
TOP_COUNTRIES_AOV = f"SELECT o.country, ROUND(SUM(oi.line_revenue) / COUNT(DISTINCT o.invoice_no), 2) AS aov {COMPLETED} GROUP BY 1 ORDER BY SUM(oi.line_revenue) DESC LIMIT 10"
NON_UK = f"SELECT o.country, ROUND(SUM(oi.line_revenue), 2) AS rev {COMPLETED} AND o.country <> 'United Kingdom' GROUP BY 1 ORDER BY rev DESC LIMIT 10"
CANCEL_RATE = (
    "SELECT o.country, ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.is_cancelled THEN o.invoice_no END) "
    "/ COUNT(DISTINCT o.invoice_no), 2) AS rate FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
    "GROUP BY 1 HAVING COUNT(DISTINCT o.invoice_no) >= 20 ORDER BY rate DESC, o.country LIMIT 10"
)
CANCEL_VALUE = (
    "SELECT o.country, ROUND(ABS(SUM(CASE WHEN o.is_cancelled THEN oi.line_revenue ELSE 0 END)), 2) AS lost "
    "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
    "GROUP BY 1 HAVING COUNT(DISTINCT o.invoice_no) >= 20 "
    "ORDER BY ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.is_cancelled THEN o.invoice_no END) / COUNT(DISTINCT o.invoice_no), 2) DESC, o.country LIMIT 10"
)
TOP_PRODUCTS = f"SELECT oi.stock_code, ROUND(SUM(oi.line_revenue), 2) AS rev {COMPLETED} GROUP BY 1 ORDER BY rev DESC LIMIT 10"
REPEAT = (
    f"WITH c AS (SELECT o.customer_id, COUNT(DISTINCT o.invoice_no) AS k, SUM(oi.line_revenue) AS ltv {COMPLETED} "
    "AND o.customer_id IS NOT NULL GROUP BY 1) "
    "SELECT ROUND(100.0 * AVG(CASE WHEN k >= 2 THEN 1 ELSE 0 END), 2) AS repeat_pct, ROUND(AVG(ltv), 2) AS avg_ltv FROM c"
)
TOP_CUSTOMERS = f"SELECT o.customer_id, ROUND(SUM(oi.line_revenue), 2) AS spend {COMPLETED} AND o.customer_id IS NOT NULL GROUP BY 1 ORDER BY spend DESC LIMIT 10"
GUEST = f"SELECT o.is_guest, ROUND(SUM(oi.line_revenue), 2) AS rev {COMPLETED} GROUP BY 1 ORDER BY rev DESC"
HOURS = f"SELECT HOUR(o.invoice_date) AS h, COUNT(DISTINCT o.invoice_no) AS n {COMPLETED} GROUP BY 1 ORDER BY 1"
TOTALS = f"SELECT ROUND(SUM(oi.line_revenue), 2) AS rev, COUNT(DISTINCT o.invoice_no) AS n {COMPLETED}"
AOV = f"SELECT ROUND(SUM(oi.line_revenue) / COUNT(DISTINCT o.invoice_no), 2) AS aov {COMPLETED}"

BENCHMARK = [
    ("What is the monthly net revenue trend?", MONTHLY),
    ("Which countries generate the most net revenue and highest AOV?", TOP_COUNTRIES_AOV),
    ("Which countries have the highest cancellation rate?", CANCEL_RATE),
    ("What are the top 10 best selling products by net revenue?", TOP_PRODUCTS),
    ("What is the repeat customer rate and average customer LTV?", REPEAT),
    ("Who are the top 10 highest spending customers?", TOP_CUSTOMERS),
    ("Compare guest checkouts vs registered customer orders", GUEST),
    ("What are the peak ordering hours of the day?", HOURS),
    ("What is the overall average order value (AOV)?", AOV),
    ("Show monthly order volume and net revenue across 2011", MONTHLY_2011),
    ("Which international country outside UK has the highest revenue?", NON_UK),
    ("How much revenue value was lost to cancelled orders by country?", CANCEL_VALUE),
    ("List top selling SKUs by units sold and revenue", TOP_PRODUCTS),
    ("What percentage of identified customers are repeat buyers?", REPEAT),
    ("Show top spending VIP customers and their country", TOP_CUSTOMERS),
    ("How much net revenue comes from guest vs registered buyers?", GUEST),
    ("Which hour of the day sees the highest order volume?", HOURS),
    ("What is total net revenue and completed order count?", TOTALS),
    ("Compare AOV across top 10 countries", TOP_COUNTRIES_AOV),
    ("Which products generated the highest net revenue?", TOP_PRODUCTS),
]


def _same_values(a: pd.Series, b: pd.Series) -> bool:
    if len(a) != len(b):
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return bool(np.allclose(a.astype(float), b.astype(float), atol=0.01, equal_nan=True))
    return a.astype(str).equals(b.astype(str))


def answer_matches(result: pd.DataFrame | None, gold: pd.DataFrame) -> bool:
    """True when every gold column appears somewhere in the result with identical values."""
    if result is None or len(result) != len(gold):
        return False
    return all(any(_same_values(result[rc], gold[gc]) for rc in result.columns) for gc in gold.columns)


def run_benchmark() -> int:
    if not DB_PATH.exists():
        build_retail_warehouse(db_path=DB_PATH)

    copilot = SQLRAGCopilot(db_path=DB_PATH)
    con = connect_read_only(DB_PATH)
    passed, total_latency = 0, 0.0

    print(f"Running {len(BENCHMARK)}-question benchmark (mode: {'gemini' if copilot.client else 'offline_fallback'})...\n")
    for idx, (question, gold_sql) in enumerate(BENCHMARK, 1):
        gold = con.execute(gold_sql).fetchdf()
        res = copilot.ask(question)
        total_latency += res.latency_sec
        ok = res.success and answer_matches(res.df, gold)
        passed += ok
        print(f"[{idx:02d}] {'PASS' if ok else 'FAIL'} | {res.latency_sec:.3f}s | {question}")
    con.close()

    print(
        f"\nBenchmark complete: {passed}/{len(BENCHMARK)} answers match the gold SQL, "
        f"avg latency={total_latency / len(BENCHMARK):.3f}s"
    )
    return passed


if __name__ == "__main__":
    run_benchmark()
