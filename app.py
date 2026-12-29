"""Flask web demo: python app.py, then open http://127.0.0.1:5000"""
import csv
import io

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from src import analysis as A
from src.agents import MAX_QUESTION_LENGTH, ManagerAgent
from src.classifier import CATEGORIES
from src.llm import log_error

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

_INIT_ERROR = None
try:
    manager = ManagerAgent()
except Exception as exc:
    manager = None
    _INIT_ERROR = str(exc)
    log_error("startup_error", f"{type(exc).__name__}: {exc}")


def _require_manager():
    if manager is None:
        return None, (
            jsonify(
                error="Application data could not be loaded. Check data/ CSV files and rerun run_pipeline.py.",
                error_code="startup_error",
            ),
            503,
        )
    return manager, None


def _filter_reviews(df, category="", product="", query=""):
    out = df
    if category and category != "All":
        out = out[out["category"] == category]
    if product and product != "All":
        out = out[out["product_name"] == product]
    if query:
        q = query.strip().lower()
        out = out[out["review_text"].astype(str).str.lower().str.contains(q, regex=False)]
    return out


def _reviews_with_products(mgr):
    orders_lookup = mgr.analyst.orders[["order_id", "product_name", "city"]].drop_duplicates("order_id")
    df = mgr.classification.classified.merge(orders_lookup, on="order_id", how="left")
    df["product_name"] = df["product_name"].fillna("Unknown")
    df["city"] = df["city"].fillna("Unknown")
    return df


@app.errorhandler(404)
def handle_404(_err):
    if request.path.startswith("/api/") or request.path == "/ask":
        return jsonify(error="Endpoint not found."), 404
    return render_template("index.html", max_len=MAX_QUESTION_LENGTH, ai_configured=bool(manager and manager.llm.is_configured()), model_name=manager.llm.model if manager else "openai/gpt-oss-120b"), 404


@app.errorhandler(500)
def handle_500(exc):
    log_error("http_500", f"{type(exc).__name__}: {exc}")
    return jsonify(error="An unexpected server error occurred. Please try again."), 500


@app.get("/")
def home():
    ai_configured = bool(manager and manager.llm.is_configured())
    model_name = manager.llm.model if manager else "openai/gpt-oss-120b"
    return render_template(
        "index.html",
        max_len=MAX_QUESTION_LENGTH,
        ai_configured=ai_configured,
        model_name=model_name,
        startup_error="Data files could not be loaded. Check data/ and restart." if _INIT_ERROR else None,
    )


@app.get("/api/health")
def health():
    if manager is None:
        return jsonify(status="degraded", data_loaded=False, ai_configured=False, kb_chunks=0), 503
    return jsonify(
        status="ok",
        data_loaded=True,
        ai_configured=manager.llm.is_configured(),
        model=manager.llm.model,
        kb_chunks=manager.store.count(),
        data_version=manager.data_ver,
    )


@app.get("/charts/<path:name>")
def chart(name):
    folder = A.OUT / "charts"
    if not (folder / name).exists():
        folder = A.ROOT / "outputs" / "charts"
    return send_from_directory(folder, name)


@app.post("/ask")
def ask():
    mgr, err = _require_manager()
    if err:
        return err

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Invalid JSON body. Send {\"question\": \"...\"}.", error_code="bad_request"), 400

    raw_q = body.get("question", "")
    if raw_q is None or not str(raw_q).strip():
        return jsonify(error="Please enter a non-empty question.", error_code="empty_input"), 400

    question = str(raw_q).strip()
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify(
            error=f"Question is too long ({len(question)} characters). Maximum is {MAX_QUESTION_LENGTH}.",
            error_code="input_too_long",
        ), 400

    try:
        result = mgr.ask(question)
        return jsonify(result)
    except Exception as exc:
        log_error("ask_error", f"{type(exc).__name__}: {exc}")
        return jsonify(error="Could not process your question right now. Please try again."), 500


@app.get("/api/dashboard")
def dashboard():
    mgr, err = _require_manager()
    if err:
        return err

    orders = mgr.analyst.orders
    s = A.summary(orders)
    rev_prod = A.revenue_by(orders, "product_name")
    top_product = rev_prod.index[0]
    top_product_rev = float(rev_prod.net_revenue.iloc[0])

    rates = mgr.classification.rates
    top_defect_by_count = rates.sort_values("defects", ascending=False).iloc[0]
    top_defect_name = str(rates.sort_values("defects", ascending=False).index[0])

    cat_counts = mgr.classification.classified["category"].value_counts().to_dict()
    ordered_cats = [
        {"category": c, "count": int(cat_counts.get(c, 0))}
        for c in ["Positive Feedback", "Delivery", "Product Defect", "Billing", "Order Fulfillment", "Unclassified"]
        if cat_counts.get(c, 0) > 0
    ]

    priorities_df = mgr.recommendation.priorities().round(2).head(12)
    priorities = [
        {
            "product": str(name),
            "net_revenue": float(row.net_revenue),
            "defects": int(row.defects),
            "defects_per_100": float(row.defects_per_100_orders),
            "return_rate_pct": float(row.return_rate_pct),
            "priority_score": float(row.priority_score),
        }
        for name, row in priorities_df.iterrows()
    ]

    chart_titles = {
        "revenue_by_product.png": "Net Revenue by Product",
        "monthly_trend.png": "Monthly Net Revenue Trend (2026)",
        "revenue_by_city.png": "Net Revenue by City",
        "revenue_by_category.png": "Net Revenue by Category",
        "review_categories.png": "Reviews by Category",
        "defect_rates.png": "Defect Complaints per 100 Completed Orders",
    }
    chart_order = list(chart_titles.keys())
    existing_charts = {p.name for d in (A.OUT / "charts", A.ROOT / "outputs" / "charts") for p in d.glob("*.png")}
    charts = [
        {"filename": fn, "title": chart_titles[fn], "url": f"/charts/{fn}"}
        for fn in chart_order
        if fn in existing_charts
    ]

    examples_path = A.DATA / "examples.csv"
    examples_accuracy = None
    if examples_path.exists():
        try:
            acc, wrong = mgr.classification.classifier.evaluate(examples_path)
            examples_accuracy = {"accuracy_pct": round(acc * 100, 1), "mismatches": len(wrong)}
        except Exception as exc:
            log_error("examples_eval_error", f"{type(exc).__name__}: {exc}")

    return jsonify(
        summary={
            "raw_orders": int(mgr.log["raw_orders"]),
            "clean_orders": int(mgr.log["clean_orders"]),
            "duplicates_removed": int(mgr.log["exact_duplicates_removed"]),
            "completed_orders": int(s["completed_orders"]),
            "net_revenue": float(s["net_revenue"]),
            "avg_order_value": float(s["avg_order_value"]),
            "return_rate_pct": round(float(s["return_rate_pct"]), 1),
            "cancel_rate_pct": round(float(s["cancel_rate_pct"]), 1),
            "top_product": str(top_product),
            "top_product_revenue": top_product_rev,
            "top_defect_product": top_defect_name,
            "top_defect_count": int(top_defect_by_count.defects),
            "top_defect_rate": round(float(top_defect_by_count.defects_per_100_orders), 1),
            "total_reviews": int(len(mgr.classification.classified)),
            "kb_chunks": int(mgr.store.count()),
            "kb_backend": mgr.store.backend,
        },
        categories=ordered_cats,
        priorities=priorities,
        charts=charts,
        examples_accuracy=examples_accuracy,
        ai_configured=mgr.llm.is_configured(),
        model=mgr.llm.model,
    )


@app.get("/api/reviews")
def reviews():
    mgr, err = _require_manager()
    if err:
        return err

    category = (request.args.get("category") or "All").strip()
    product = (request.args.get("product") or "All").strip()
    q = (request.args.get("q") or "").strip()[:200]
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    try:
        limit = max(10, min(100, int(request.args.get("limit", 25))))
    except ValueError:
        limit = 25

    df = _reviews_with_products(mgr)
    filtered = _filter_reviews(df, category=category, product=product, query=q)
    total = int(len(filtered))
    total_pages = max(1, (total + limit - 1) // limit)
    page = min(page, total_pages)
    start = (page - 1) * limit
    chunk = filtered.iloc[start:start + limit]

    rows = [
        {
            "review_id": int(r.review_id),
            "order_id": int(r.order_id),
            "product_name": str(r.product_name),
            "city": str(r.city),
            "category": str(r.category),
            "method": str(r.method),
            "review_text": str(r.review_text),
        }
        for r in chunk.itertuples(index=False)
    ]

    all_cats = [c for c in CATEGORIES if c in set(df["category"])]
    if "Unclassified" in set(df["category"]):
        all_cats.append("Unclassified")
    all_prods = sorted(df["product_name"].dropna().unique().tolist())

    return jsonify(
        reviews=rows,
        total=total,
        total_all=int(len(df)),
        page=page,
        limit=limit,
        total_pages=total_pages,
        categories=all_cats,
        products=all_prods,
    )


@app.get("/api/reviews/download")
def download_reviews():
    mgr, err = _require_manager()
    if err:
        return err

    category = (request.args.get("category") or "All").strip()
    product = (request.args.get("product") or "All").strip()
    q = (request.args.get("q") or "").strip()[:200]

    df = _reviews_with_products(mgr)
    filtered = _filter_reviews(df, category=category, product=product, query=q)

    buf = io.StringIO()
    cols = ["review_id", "order_id", "product_name", "city", "review_text", "category", "method"]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in filtered[cols].to_dict(orient="records"):
        writer.writerow(row)

    filename = "classified_reviews.csv" if category == "All" and product == "All" and not q else "filtered_reviews.csv"
    return Response(
        buf.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# if __name__ == "__main__":
#     app.run(host="127.0.0.1", port=5000, debug=False)
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
@app.get("/api/index")
@app.get("/api/index.py")
def _vercel_debug():
    from flask import request as _r
    return {"path": _r.path, "full_path": _r.full_path,
            "headers": {k: v for k, v in _r.headers.items()
                        if "vercel" in k.lower() or "forward" in k.lower()
                        or "matched" in k.lower() or "original" in k.lower()}}
