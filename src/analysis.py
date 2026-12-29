"""Task 1a: cleaning, sales metrics. Revenue = completed orders, after discount."""
import hashlib
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# DATA, OUT = ROOT / "data", ROOT / "outputs"
DATA = ROOT / "data"
OUT = Path("/tmp/outputs") if os.getenv("VERCEL") else ROOT / "outputs"

REQUIRED_ORDER_COLS = {
    "order_id", "order_date", "city", "product_id",
    "units", "discount_pct", "channel", "status",
}
REQUIRED_PRODUCT_COLS = {"product_id", "product_name", "category", "price_pkr"}
REQUIRED_REVIEW_COLS = {"review_id", "order_id", "review_text"}


def _read_csv_checked(path, required_cols):
    if not path.exists():
        raise FileNotFoundError(f"Required data file is missing: {path.name}")
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Data file is empty: {path.name}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Data file is malformed CSV: {path.name}") from exc
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {', '.join(missing)}")
    if df.empty:
        raise ValueError(f"Data file has no rows: {path.name}")
    return df


def load_data(data_dir=DATA):
    data_dir = Path(data_dir)
    orders = _read_csv_checked(data_dir / "orders.csv", REQUIRED_ORDER_COLS)
    products = _read_csv_checked(data_dir / "products.csv", REQUIRED_PRODUCT_COLS)
    reviews = _read_csv_checked(data_dir / "reviews.csv", REQUIRED_REVIEW_COLS)
    log = {"raw_orders": len(orders)}

    for col in ("city", "channel", "status"):
        orders[col] = orders[col].astype(str).str.strip().str.title()
    orders = orders.drop_duplicates()
    log["exact_duplicates_removed"] = log["raw_orders"] - len(orders)
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")

    valid = (orders.order_date.notna() & (orders.units > 0)
             & orders.discount_pct.between(0, 100)
             & orders.product_id.isin(products.product_id))
    log["invalid_rows_removed"] = int((~valid).sum())
    orders = orders[valid]
    if orders.order_id.duplicated().any():
        raise ValueError("Conflicting rows share an order_id; inspect orders.csv")

    orders = orders.merge(products, on="product_id", validate="many_to_one")
    orders["gross_revenue"] = orders.units * orders.price_pkr
    orders["net_revenue"] = orders.gross_revenue * (1 - orders.discount_pct / 100)
    orders["month"] = orders.order_date.dt.strftime("%Y-%m")
    log["clean_orders"] = len(orders)
    return orders, products, reviews, log


def data_version(data_dir=DATA):
    """Short SHA-256 fingerprint of all CSVs and Knowledge Base text files."""
    data_dir = Path(data_dir)
    h = hashlib.sha256()
    for name in ("orders.csv", "products.csv", "reviews.csv"):
        p = data_dir / name
        if p.exists():
            h.update(name.encode("utf-8"))
            h.update(p.read_bytes())
    kb = data_dir / "Knowledge_Base"
    if kb.exists():
        for p in sorted(kb.glob("*.txt")):
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def completed(orders):
    return orders[orders.status == "Completed"]


def revenue_by(orders, column):
    return (completed(orders).groupby(column)
            .agg(orders=("order_id", "count"), units=("units", "sum"),
                 net_revenue=("net_revenue", "sum"))
            .sort_values("net_revenue", ascending=False))


def monthly_trend(orders):
    t = revenue_by(orders, "month").sort_index()
    t["change_pct"] = t.net_revenue.pct_change() * 100
    return t


def summary(orders):
    c = completed(orders)
    return {"net_revenue": float(c.net_revenue.sum()),
            "gross_revenue": float(c.gross_revenue.sum()),
            "completed_orders": len(c), "units": int(c.units.sum()),
            "avg_order_value": float(c.net_revenue.mean()),
            "return_rate_pct": float((orders.status == "Returned").mean() * 100),
            "cancel_rate_pct": float((orders.status == "Cancelled").mean() * 100)}
