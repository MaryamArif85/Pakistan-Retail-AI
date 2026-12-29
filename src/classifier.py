"""Task 1b: review classification with transparent keyword rules.

Text matching no rule falls back to nearest-example TF-IDF similarity, and is
labelled 'Unclassified' when nothing is similar enough. Optionally, an LLM
batch callback can classify unique unmatched texts in a single request.
"""
import re
import pandas as pd
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:  # slim deploy (Vercel): pure-Python TF-IDF, same maths
    TfidfVectorizer = None
from .tfidf import TfidfIndex

CATEGORIES = ["Delivery", "Product Defect", "Billing", "Order Fulfillment", "Positive Feedback"]

RULES = {
    "Order Fulfillment": [r"accessor\w+ (was |is )?missing", r"part of .*order .*missing",
                          r"box was empty", r"different colou?r", r"wrong (product|item)",
                          r"missing (item|product|part)", r"incorrect (product|item|model)",
                          r"cable .*missing", r"completely different",
                          r"only \w+ of the \w+ ordered items", r"ordered .*received"],
    "Billing": [r"charged", r"refund", r"invoice", r"receipt", r"deducted .*twice",
                r"discount .*not", r"payment", r"\bbill"],
    "Delivery": [r"tracking", r"track my shipment", r"wrong (address|location)",
                 r"arrived .*late", r"\blate\b", r"postpone", r"courier", r"deliver",
                 r"parcel .*(lost|delay)"],
    "Product Defect": [r"crack", r"switch\w* off", r"broken", r"overheat", r"extremely hot",
                       r"stopped (working|functioning)", r"flicker", r"unusual noise",
                       r"defect", r"faulty", r"not work"],
    "Positive Feedback": [r"works perfectly", r"great value", r"excellent", r"satisfied",
                          r"purchase again", r"\blove\b", r"\bhappy\b",
                          r"exceeded my expectations", r"recommend .*to everyone",
                          r"as advertised"],
}


class ReviewClassifier:
    def __init__(self):
        examples = [(re.sub(r"\\[bw][+*?]?|[^a-z ]", " ", p), cat)
                    for cat, pats in RULES.items() for p in pats]
        self.labels = [c for _, c in examples]
        texts = [t for t, _ in examples]
        self.index = TfidfIndex(texts, analyzer="char_wb", ngram_range=(3, 5))
        if TfidfVectorizer is not None:
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            self.matrix = self.vec.fit_transform(texts)

    def classify(self, text):
        """Return (category, method)."""
        low = str(text).lower()
        hits = [c for c, pats in RULES.items() if any(re.search(p, low) for p in pats)]
        # praise words must not override a complaint in the same review
        complaints = [c for c in hits if c != "Positive Feedback"]
        if complaints:
            return complaints[0], "rule"
        if hits and not re.search(r"\b(not|never|but)\b|n't", low):
            return "Positive Feedback", "rule"
        if TfidfVectorizer is not None:
            sims = list(cosine_similarity(self.vec.transform([low]), self.matrix)[0])
        else:
            sims = self.index.similarities(low)
        best = max(range(len(sims)), key=lambda i: sims[i])
        # Require stronger char-ngram overlap (0.45) so generic words like "product"
        # do not misroute unmatched reviews into Order Fulfillment.
        if sims[best] >= 0.45 and self.labels[best] != "Positive Feedback":
            return self.labels[best], "similarity"
        return "Unclassified", "none"

    def classify_frame(self, reviews, llm_batch_fn=None):
        """Classify all reviews locally; optionally batch unique unmatched texts to LLM."""
        out = reviews.copy()
        result = [self.classify(t) for t in out.review_text]
        out["category"] = [r[0] for r in result]
        out["method"] = [r[1] for r in result]

        if llm_batch_fn is not None:
            unmatched_mask = out["category"] == "Unclassified"
            if unmatched_mask.any():
                unique_texts = sorted(out.loc[unmatched_mask, "review_text"].astype(str).unique().tolist())
                mapping = llm_batch_fn(unique_texts) or {}
                for idx in out.index[unmatched_mask]:
                    txt = str(out.at[idx, "review_text"])
                    label = mapping.get(txt)
                    if label in CATEGORIES:
                        out.at[idx, "category"] = label
                        out.at[idx, "method"] = "llm_batch"
        return out

    def evaluate(self, path):
        """Score against a labelled CSV (e.g. the organisers' examples.csv)."""
        df = pd.read_csv(path)
        cols = {c.lower(): c for c in df.columns}
        text = next(cols[c] for c in ("review_text", "review", "text") if c in cols)
        label = next(cols[c] for c in ("category", "label", "class") if c in cols)
        pred = [self.classify(t)[0] for t in df[text]]
        same = [p.lower() == str(a).strip().lower() for p, a in zip(pred, df[label])]
        wrong = [(t, a, p) for t, a, p, ok in zip(df[text], df[label], pred, same) if not ok]
        return sum(same) / len(same), wrong


def defect_rates(classified, orders):
    """Defect complaints per product, per 100 completed orders and as share of reviews."""
    j = classified.merge(orders[["order_id", "product_name"]], on="order_id", validate="many_to_one")
    g = j.groupby("product_name")
    out = pd.DataFrame({"reviews": g.size(),
                        "defects": g.category.apply(lambda s: int((s == "Product Defect").sum()))})
    done = orders[orders.status == "Completed"].groupby("product_name").size()
    out["completed_orders"] = done.reindex(out.index)
    out["defects_per_100_orders"] = out.defects / out.completed_orders * 100
    out["defect_share_of_reviews_pct"] = out.defects / out.reviews * 100
    return out.sort_values("defects_per_100_orders", ascending=False)
