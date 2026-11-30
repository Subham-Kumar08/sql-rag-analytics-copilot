"""Benchmark script: Evaluates Text-to-SQL execution accuracy & latency across 20 real-data KPI questions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.copilot import SQLRAGCopilot
from src.data_pipeline import DB_PATH, build_retail_warehouse


BENCHMARK_QUESTIONS = [
    "What is the monthly net revenue trend?",
    "Which countries generate the most net revenue and highest AOV?",
    "Which countries have the highest cancellation rate?",
    "What are the top 10 best selling products by net revenue?",
    "What is the repeat customer rate and average customer LTV?",
    "Who are the top 10 highest spending customers?",
    "Compare guest checkouts vs registered customer orders",
    "What are the peak ordering hours of the day?",
    "What is the overall average order value (AOV)?",
    "Show monthly order volume and net revenue across 2011",
    "Which international country outside UK has the highest revenue?",
    "How much revenue value was lost to cancelled orders by country?",
    "List top selling SKUs by units sold and revenue",
    "What percentage of identified customers are repeat buyers?",
    "Show top spending VIP customers and their country",
    "How much net revenue comes from guest vs registered buyers?",
    "Which hour of the day sees the highest order volume?",
    "What is total net revenue and completed order count?",
    "Compare AOV across top 10 countries",
    "Which products generated the highest net revenue?",
]


def run_benchmark() -> None:
    if not DB_PATH.exists():
        build_retail_warehouse(db_path=DB_PATH)

    copilot = SQLRAGCopilot(db_path=DB_PATH)
    passed = 0
    total_latency = 0.0

    print(f"Running {len(BENCHMARK_QUESTIONS)}-question benchmark (mode: {'gemini' if copilot.client else 'offline_fallback'})...\n")
    for idx, q in enumerate(BENCHMARK_QUESTIONS, 1):
        res = copilot.ask(q)
        total_latency += res.latency_sec
        has_rows = res.df is not None and len(res.df) > 0
        ok = res.success and has_rows
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        rows = len(res.df) if res.df is not None else 0
        print(f"[{idx:02d}] {status} | {res.latency_sec:.3f}s | rows={rows:<3} | {q}")

    acc = 100.0 * passed / len(BENCHMARK_QUESTIONS)
    avg_lat = total_latency / len(BENCHMARK_QUESTIONS)
    print(f"\nBenchmark Complete: {passed}/{len(BENCHMARK_QUESTIONS)} passed ({acc:.1f}% execution accuracy), avg latency={avg_lat:.3f}s")


if __name__ == "__main__":
    run_benchmark()
