"""Run Tasks 1 and 2: clean, analyse, classify, chart, build the vector store."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import analysis as A
from src.agents import ManagerAgent


def bar(series, title, filename, fmt, horizontal=True):
    fig, ax = plt.subplots(figsize=(9, 5))
    s = series.iloc[::-1] if horizontal else series
    draw = ax.barh if horizontal else ax.bar
    bars = draw([str(i) for i in s.index], s.values, color="#2a78d6")
    ax.bar_label(bars, labels=[fmt(v) for v in s.values], padding=3, fontsize=9)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right", "left" if not horizontal else "bottom"]].set_visible(False)
    (ax.xaxis if horizontal else ax.yaxis).set_visible(False)
    ax.margins(x=0.12 if horizontal else 0.02, y=0.12 if not horizontal else 0.02)
    fig.tight_layout()
    fig.savefig(A.OUT / "charts" / filename, dpi=150)
    plt.close(fig)


def main():
    (A.OUT / "charts").mkdir(parents=True, exist_ok=True)
    m = ManagerAgent()
    orders, cls = m.analyst.orders, m.classification
    millions = lambda v: f"PKR {v / 1e6:.1f}M"

    cls.classified.to_csv(A.OUT / "classified_reviews.csv", index=False)
    # Official hackathon submission format: review_id, predicted_label
    predictions = cls.classified[["review_id", "category"]].rename(columns={"category": "predicted_label"})
    predictions.to_csv(A.OUT / "predictions.csv", index=False)

    cls.rates.round(2).to_csv(A.OUT / "defect_rates.csv")
    m.recommendation.priorities().round(2).to_csv(A.OUT / "product_priorities.csv")
    A.monthly_trend(orders).round(2).to_csv(A.OUT / "monthly_trend.csv")
    A.revenue_by(orders, "channel").round(2).to_csv(A.OUT / "channel_comparison.csv")
    orders.to_csv(A.OUT / "clean_orders.csv", index=False)

    # Feedback comparison across product categories (Task 1 additional analysis)
    joined_cat = cls.classified.merge(
        orders[["order_id", "category"]].rename(columns={"category": "product_category"}),
        on="order_id",
        validate="many_to_one",
    )
    feedback_by_cat = joined_cat.pivot_table(
        index="product_category", columns="category", values="review_id", aggfunc="count", fill_value=0
    )
    feedback_by_cat.to_csv(A.OUT / "feedback_by_category.csv")

    bar(A.revenue_by(orders, "product_name").net_revenue, "Net revenue by product", "revenue_by_product.png", millions)
    bar(A.monthly_trend(orders).net_revenue, "Net revenue by month, 2026", "monthly_trend.png", millions, False)
    bar(A.revenue_by(orders, "category").net_revenue, "Net revenue by category", "revenue_by_category.png", millions)
    bar(A.revenue_by(orders, "city").net_revenue, "Net revenue by city", "revenue_by_city.png", millions)
    bar(cls.classified.category.value_counts(), "Reviews by category", "review_categories.png", lambda v: f"{v:.0f}")
    bar(cls.rates.defects_per_100_orders, "Defect complaints per 100 completed orders",
        "defect_rates.png", lambda v: f"{v:.1f}")

    print("Cleaning:", m.log)
    print("Missing values in clean_orders:", int(orders.isna().sum().sum()))
    print("Summary:", {k: round(v, 2) for k, v in A.summary(orders).items()})
    print("Top 5 products:", A.revenue_by(orders, "product_name").net_revenue.head(5).round(2).to_dict())
    print("Online vs Store:", A.revenue_by(orders, "channel").net_revenue.round(2).to_dict())
    print("Classification:", cls.classified.category.value_counts().to_dict())
    print("Methods:", cls.classified.method.value_counts().to_dict())
    examples = A.DATA / "examples.csv"
    if examples.exists():
        import pandas as pd
        total_ex = len(pd.read_csv(examples))
        acc, wrong = cls.classifier.evaluate(examples)
        print(f"examples.csv check (not in final evaluation): {acc:.1%} ({total_ex - len(wrong)}/{total_ex}); mismatches: {len(wrong)}")
        for item in wrong:
            print("  MISS:", item)
    else:
        print("data/examples.csv not found: classifier accuracy not measured.")
    print("Outputs written to", A.OUT)


if __name__ == "__main__":
    main()
