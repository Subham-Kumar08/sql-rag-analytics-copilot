"""ETL Pipeline: Cleans the real UCI Online Retail dataset (541K+ rows) into a DuckDB analytical warehouse."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple
import duckdb
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_XLSX_PATH = ROOT_DIR / "data" / "raw" / "Online Retail.xlsx"
DB_PATH = ROOT_DIR / "data" / "retail.duckdb"
UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def download_uci_retail(raw_path: Path = RAW_XLSX_PATH) -> Path:
    """Download and extract the UCI Online Retail Excel file if not already cached locally."""
    if raw_path.exists():
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=90).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(raw_path.parent)
    return raw_path


def build_retail_warehouse(
    raw_path: Path = RAW_XLSX_PATH,
    db_path: Path = DB_PATH,
) -> dict[str, int]:
    """Clean raw UCI Online Retail transactions and load normalized tables into DuckDB."""
    download_uci_retail(raw_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    df = pd.read_excel(raw_path, engine="openpyxl")
    raw_rows = len(df)

    # 1. Standardize string columns
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Country"] = df["Country"].astype(str).str.strip()
    df["Description"] = df["Description"].fillna("Unknown Product").astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # 2. Remove exact duplicates
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dedup - len(df)

    # 3. Filter invalid prices/quantities (UnitPrice <= 0 are free samples/damaged write-offs/errors)
    before_price = len(df)
    df = df[(df["UnitPrice"] > 0) & (df["Quantity"] != 0)].copy()
    invalid_price_removed = before_price - len(df)

    # 4. Flag cancellations ('C' prefix on InvoiceNo or negative Quantity)
    df["is_cancelled"] = df["InvoiceNo"].str.startswith("C") | (df["Quantity"] < 0)
    df["is_guest"] = df["CustomerID"].isna()
    df["customer_id"] = df["CustomerID"].astype("Int64")
    df["line_revenue"] = (df["Quantity"] * df["UnitPrice"]).round(2)

    # 5. Build normalized analytical tables
    # Customers table (identified customers only)
    ident = df[df["customer_id"].notna()].copy()
    customers = (
        ident.sort_values("InvoiceDate")
        .groupby("customer_id", as_index=False)
        .agg(
            country=("Country", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
            first_order_date=("InvoiceDate", "min"),
        )
    )
    customers["customer_id"] = customers["customer_id"].astype("int64")

    # Products table (canonical description per StockCode)
    pos_items = df[~df["is_cancelled"]].copy()
    prod_desc = (
        df[df["Description"] != "Unknown Product"]
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    )
    prod_price = pos_items.groupby("StockCode")["UnitPrice"].mean().round(2)
    products = (
        pd.DataFrame({"stock_code": df["StockCode"].unique()})
        .assign(
            description=lambda x: x["stock_code"].map(prod_desc).fillna("Unknown Product"),
            avg_unit_price=lambda x: x["stock_code"].map(prod_price).fillna(0.0),
        )
    )

    # Orders table (1 row per unique InvoiceNo)
    orders = (
        df.groupby("InvoiceNo", as_index=False)
        .agg(
            customer_id=("customer_id", "first"),
            country=("Country", "first"),
            invoice_date=("InvoiceDate", "min"),
            is_cancelled=("is_cancelled", "max"),
            is_guest=("is_guest", "max"),
        )
        .rename(columns={"InvoiceNo": "invoice_no"})
    )

    # Order items table (line-level facts)
    order_items = pd.DataFrame(
        {
            "order_item_id": range(1, len(df) + 1),
            "invoice_no": df["InvoiceNo"].values,
            "stock_code": df["StockCode"].values,
            "quantity": df["Quantity"].astype("int64").values,
            "unit_price": df["UnitPrice"].astype("float64").round(2).values,
            "line_revenue": df["line_revenue"].astype("float64").values,
        }
    )

    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE customers AS SELECT * FROM customers")
    con.execute("CREATE TABLE products AS SELECT * FROM products")
    con.execute("CREATE TABLE orders AS SELECT * FROM orders")
    con.execute("CREATE TABLE order_items AS SELECT * FROM order_items")

    stats = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_price_removed": invalid_price_removed,
        "customers": con.execute("SELECT COUNT(*) FROM customers").fetchone()[0],
        "products": con.execute("SELECT COUNT(*) FROM products").fetchone()[0],
        "orders": con.execute("SELECT COUNT(*) FROM orders").fetchone()[0],
        "order_items": con.execute("SELECT COUNT(*) FROM order_items").fetchone()[0],
    }
    con.close()
    return stats


def _sanitize_identifier(name: str, fallback: str = "col") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned


def load_uploaded_file_to_duckdb(
    file_bytes: bytes,
    filename: str,
    db_path: Path,
) -> Tuple[str, pd.DataFrame]:
    """Parse an uploaded CSV or Excel file, sanitize column names, and load into DuckDB."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin1")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Please upload a .csv or .xlsx file.")

    df = df.dropna(how="all")
    if df.empty:
        raise ValueError("Uploaded file contains 0 rows.")

    # Sanitize and deduplicate column names so generated SQL never fails on spaces/symbols
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for idx, col in enumerate(df.columns):
        base = _sanitize_identifier(str(col), fallback=f"col_{idx}")
        count = seen.get(base, 0)
        seen[base] = count + 1
        new_cols.append(base if count == 0 else f"{base}_{count}")
    df.columns = new_cols

    table_name = _sanitize_identifier(Path(filename).stem, fallback="uploaded_data")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM df")
    con.close()
    return table_name, df


if __name__ == "__main__":
    stats = build_retail_warehouse()
    print(f"Built DuckDB warehouse at {DB_PATH}")
    print(
        f"ETL Audit: raw={stats['raw_rows']:,}, "
        f"duplicates_removed={stats['duplicates_removed']:,}, "
        f"invalid_price_removed={stats['invalid_price_removed']:,}"
    )
    for tbl in ["customers", "products", "orders", "order_items"]:
        print(f"  - {tbl}: {stats[tbl]:,} rows")
