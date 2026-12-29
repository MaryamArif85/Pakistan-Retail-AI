import json
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)

from src import analysis as A
from src.agents import MAX_QUESTION_LENGTH, ManagerAgent
from src.classifier import ReviewClassifier
from src.llm import AnswerCache, GroqClient, validate_citations, validate_route
from src.rag import KnowledgeAgent, VectorStore


def _httpx_req():
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _httpx_resp(status=429, headers=None, body=None):
    return httpx.Response(
        status_code=status,
        headers=headers or {},
        json=body or {"error": {"message": "err"}},
        request=_httpx_req(),
    )


def _fake_completion(content, finish_reason="stop", prompt_tokens=40, completion_tokens=20):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _client_with_side_effects(effects, sleep_calls=None, api_key="gsk_test_secret_1234567890", log_path=None):
    idx = {"i": 0}

    def create(**kwargs):
        eff = effects[min(idx["i"], len(effects) - 1)]
        idx["i"] += 1
        if isinstance(eff, Exception):
            raise eff
        return eff

    def factory(_key, _timeout):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    sleeps = sleep_calls if sleep_calls is not None else []
    kwargs = {"api_key": api_key, "client_factory": factory, "sleep_fn": sleeps.append}
    if log_path is not None:
        kwargs["log_path"] = log_path
    return GroqClient(**kwargs), idx


@pytest.fixture(scope="module")
def m(tmp_path_factory):
    cache_path = tmp_path_factory.mktemp("cache") / "llm_cache.json"
    llm = GroqClient(api_key="")  # force offline mode for deterministic baseline checks
    return ManagerAgent(llm_client=llm, cache=AnswerCache(cache_path))


# --- Verified Task 1 & 2 numbers ---

def test_verified_figures(m):
    assert m.log["raw_orders"] == 5015
    assert m.log["exact_duplicates_removed"] == 15
    assert m.log["clean_orders"] == 5000

    s = A.summary(m.analyst.orders)
    assert round(s["net_revenue"]) == 96_508_360

    rev = A.revenue_by(m.analyst.orders, "product_name")
    assert rev.index[0] == "Cooler"
    assert round(rev.net_revenue.iloc[0]) == 24_508_150

    cats = m.classification.classified.category.value_counts().to_dict()
    assert cats == {
        "Positive Feedback": 639,
        "Delivery": 190,
        "Product Defect": 184,
        "Billing": 102,
        "Order Fulfillment": 85,
    }

    rates = m.classification.rates
    assert rates.index[0] == "Earbuds"
    assert int(rates.defects.iloc[0]) == 37
    assert round(float(rates.defects_per_100_orders.iloc[0]), 1) == 9.4


def test_every_review_classified(m):
    c = m.classification.classified
    assert len(c) == 1200 and "Unclassified" not in set(c.category)


@pytest.mark.parametrize("question,expected", [
    ("What is the total revenue of the company?", "96,508,360"),
    ("Which product generated the highest revenue?", "Cooler had the highest"),
    ("Which city has the highest sales?", "Karachi had the highest"),
    ("Which product received the most defect complaints?", "Earbuds received the most"),
    ("Which product has the highest defect complaint rate?", "9.4 per 100"),
    ("What is the company's refund policy?", "5-7 business days"),
    ("What is the company's return policy?", "14 days"),
    ("What is the warranty period for earbuds?", "six-month"),
    ("Can a customer return an opened product?", "Opened earbuds"),
    ("Which products should management investigate first?", "1. Cooler"),
    ("Can a customer replace defective earbuds after five days?", "Yes, if"),
    ("Can a customer replace defective earbuds after ten days?", "Not as a replacement"),
    ("Analyze customer complaints and recommend improvements based on company policies.", "[Delivery_Policy.txt#3]"),
    ("Generate an overall business performance summary.", "96,508,360"),
    ("What is the warranty on headphones?", "six-month"),
    ("What is the warranty on the fan?", "twelve-month"),
    ("How much does the Air Fryer cost?", "17,200"),
    ("What should a customer do if charged twice?", "both transaction references"),
])
def test_answers(m, question, expected):
    r = m.ask(question)
    assert expected in r["answer"]
    assert r["mode"] == "offline"
    assert r["tokens"]["total"] == 0


def test_predictions_csv_and_examples_labels():
    pred_path = A.OUT / "predictions.csv"
    assert pred_path.exists()
    pred = pd.read_csv(pred_path)
    assert list(pred.columns) == ["review_id", "predicted_label"]
    assert len(pred) == 1200

    ex_path = A.DATA / "examples.csv"
    assert ex_path.exists()
    ex = pd.read_csv(ex_path)
    assert set(pred["predicted_label"]).issubset(set(ex["label"]))


@pytest.mark.parametrize("question", [
    "Do you offer installment payments?",
    "What is the shipping cost to Karachi?",
    "Who is the CEO?",
    "Do you accept cash on delivery?",
    "Do you deliver to Quetta?",
])
def test_refuses_without_evidence(m, question):
    r = m.ask(question)
    assert "don't have enough information" in r["answer"]
    assert r["supported"] is False


# --- ChromaDB tests ---

def test_chromadb_lazy_rebuild_and_metadata(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    p = kb / "Test_Policy.txt"
    p.write_text("Orders ship within two business days.", encoding="utf-8")
    db = tmp_path / "db"

    s1 = VectorStore(db_path=db, folder=kb)
    assert s1.rebuilt is True
    assert s1.count() == 1
    hits = s1.search("shipping time", k=1)
    assert hits[0]["source"] == "Test_Policy.txt"
    assert hits[0]["id"] == "Test_Policy.txt#1"

    # Second load with unchanged docs must NOT rebuild
    s2 = VectorStore(db_path=db, folder=kb)
    assert s2.rebuilt is False
    assert s2.count() == 1

    # Changing a doc MUST rebuild
    p.write_text("Orders ship within three business days.", encoding="utf-8")
    s3 = VectorStore(db_path=db, folder=kb)
    assert s3.rebuilt is True
    assert "three" in s3.search("shipping time", k=1)[0]["text"]


def test_empty_vector_store(tmp_path):
    kb = tmp_path / "empty_kb"
    kb.mkdir()
    db = tmp_path / "empty_db"
    store = VectorStore(db_path=db, folder=kb)
    assert store.is_empty is True
    assert store.count() == 0
    assert store.search("refund") == []

    agent = KnowledgeAgent(store)
    res = agent.run("What is the refund policy?")
    assert res["supported"] is False
    assert res["empty_store"] is True
    assert "empty" in res["answer"].lower()


# --- Data validation error handling ---

def test_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="orders.csv"):
        A.load_data(tmp_path)


def test_data_empty_or_malformed_csv(tmp_path):
    (tmp_path / "orders.csv").write_text("", encoding="utf-8")
    (tmp_path / "products.csv").write_text("product_id,product_name,category,price_pkr\n1,Fan,Cooling,8500\n", encoding="utf-8")
    (tmp_path / "reviews.csv").write_text("review_id,order_id,review_text\n1,1,Good\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        A.load_data(tmp_path)


def test_data_missing_columns(tmp_path):
    (tmp_path / "orders.csv").write_text("order_id,units\n1,2\n", encoding="utf-8")
    (tmp_path / "products.csv").write_text("product_id,product_name,category,price_pkr\n1,Fan,Cooling,8500\n", encoding="utf-8")
    (tmp_path / "reviews.csv").write_text("review_id,order_id,review_text\n1,1,Good\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        A.load_data(tmp_path)


# --- Groq LLM error handling (mocked, 0 quota) ---

def test_llm_missing_key(tmp_path):
    client = GroqClient(api_key="", log_path=tmp_path / "err.log")
    res = client.chat([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "missing_key" and res.calls == 0


def test_llm_auth_error_401_and_secret_redaction(tmp_path):
    log_file = tmp_path / "err.log"
    secret = "gsk_supersecretkeyvalue999"
    err = AuthenticationError(f"Invalid key {secret}", response=_httpx_resp(401), body={})
    client, _ = _client_with_side_effects([err], api_key=secret, log_path=log_file)
    res = client.chat([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "auth_error"
    logged = log_file.read_text(encoding="utf-8")
    assert secret not in logged
    assert "[REDACTED]" in logged


def test_llm_429_short_retry_after_retries_once(tmp_path):
    sleeps = []
    err = RateLimitError("Rate limited", response=_httpx_resp(429, headers={"retry-after": "1"}), body={})
    client, counter = _client_with_side_effects([err, _fake_completion("Recovered answer")], sleep_calls=sleeps, log_path=tmp_path / "err.log")
    res = client.chat([{"role": "user", "content": "hi"}])
    assert res.ok and res.content == "Recovered answer"
    assert counter["i"] == 2 and sleeps == [1.0]


def test_llm_429_long_retry_after_falls_back_immediately(tmp_path):
    sleeps = []
    err = RateLimitError("Rate limited", response=_httpx_resp(429, headers={"retry-after": "35"}), body={})
    client, counter = _client_with_side_effects([err], sleep_calls=sleeps, log_path=tmp_path / "err.log")
    res = client.chat([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "rate_limit_long"
    assert counter["i"] == 1 and sleeps == []


def test_llm_daily_limit_falls_back_immediately(tmp_path):
    sleeps = []
    err = RateLimitError("Rate limit reached: tokens per day (TPD)", response=_httpx_resp(429), body={})
    client, counter = _client_with_side_effects([err], sleep_calls=sleeps, log_path=tmp_path / "err.log")
    res = client.chat([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "daily_limit"
    assert counter["i"] == 1 and sleeps == []


def test_llm_timeout_and_network_error(tmp_path):
    c1, _ = _client_with_side_effects([APITimeoutError(request=_httpx_req())], log_path=tmp_path / "err.log")
    r1 = c1.chat([{"role": "user", "content": "hi"}])
    assert not r1.ok and r1.error_code == "timeout"

    c2, _ = _client_with_side_effects([APIConnectionError(request=_httpx_req())], log_path=tmp_path / "err.log")
    r2 = c2.chat([{"role": "user", "content": "hi"}])
    assert not r2.ok and r2.error_code == "network_error"


def test_llm_5xx_retries_max_twice(tmp_path):
    sleeps = []
    err = InternalServerError("Server error", response=_httpx_resp(503), body={})
    client, counter = _client_with_side_effects([err, err, err], sleep_calls=sleeps, log_path=tmp_path / "err.log")
    res = client.chat([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "server_error"
    assert counter["i"] == 3  # 1 initial + 2 retries
    assert sleeps == [0.5, 1.0]


def test_llm_400_and_model_unavailable(tmp_path):
    e400 = BadRequestError("Bad request", response=_httpx_resp(400), body={})
    c1, _ = _client_with_side_effects([e400], log_path=tmp_path / "err.log")
    assert c1.chat([{"role": "user", "content": "hi"}]).error_code == "bad_request"

    e404 = NotFoundError("model_not_found", response=_httpx_resp(404), body={})
    c2, _ = _client_with_side_effects([e404], log_path=tmp_path / "err.log")
    assert c2.chat([{"role": "user", "content": "hi"}]).error_code == "model_unavailable"


def test_llm_empty_truncated_invalid_json(tmp_path):
    c_empty, _ = _client_with_side_effects([_fake_completion("   ")], log_path=tmp_path / "err.log")
    assert c_empty.chat([{"role": "user", "content": "hi"}]).error_code == "empty_reply"

    c_trunc, _ = _client_with_side_effects([_fake_completion("half ans", finish_reason="length")], log_path=tmp_path / "err.log")
    assert c_trunc.chat([{"role": "user", "content": "hi"}]).error_code == "truncated_reply"

    c_json, _ = _client_with_side_effects([_fake_completion("{not valid json")], log_path=tmp_path / "err.log")
    assert c_json.chat([{"role": "user", "content": "hi"}], expect_json=True).error_code == "invalid_json"


def test_citation_validation_rejects_hallucinated_source(tmp_path):
    ok, bad = validate_citations("Policy says 5-7 days [Billing_Policy.txt#1].", ["Billing_Policy.txt#1"])
    assert ok and bad == []

    ok2, bad2 = validate_citations("See [Fake_Doc.txt#9].", ["Billing_Policy.txt#1"])
    assert not ok2 and bad2 == ["Fake_Doc.txt#9"]

    client, _ = _client_with_side_effects(
        [_fake_completion("Based on [Fake_Doc.txt#9], refunds are instant.")],
        log_path=tmp_path / "err.log",
    )
    res = client.synthesize_answer("refund?", "Refunds take 5-7 days [Billing_Policy.txt#1].", ["Billing_Policy.txt#1"])
    assert not res.ok and res.error_code == "invalid_citation"


def test_route_validation():
    good, err = validate_route(
        {"agents": ["analyst"], "city": "karachi", "product": "Cooler", "month": "2026-01"},
        ["Karachi", "Lahore"], ["Cooler", "Fan"], ["2026-01", "2026-02"],
    )
    assert err is None and good["city"] == "Karachi"

    bad, err2 = validate_route(
        {"agents": ["hacker"], "city": None, "product": None, "month": None},
        ["Karachi"], ["Cooler"], ["2026-01"],
    )
    assert bad is None and "disallowed agent" in err2


# --- Low-token & caching & unique batching tests ---

def test_cache_and_max_two_calls_and_zero_call_rules(tmp_path):
    route_json = json.dumps({"agents": ["analyst"], "city": "Lahore", "product": None, "month": None})
    synth_text = "Lahore net revenue was computed from completed orders."
    client, counter = _client_with_side_effects([
        _fake_completion(route_json, prompt_tokens=90, completion_tokens=20),
        _fake_completion(synth_text, prompt_tokens=110, completion_tokens=30),
    ], log_path=tmp_path / "err.log")
    cache = AnswerCache(tmp_path / "llm_cache.json")
    mgr = ManagerAgent(llm_client=client, cache=cache)

    # Zero-call rule query MUST use 0 LLM calls
    r_simple = mgr.ask("How much does the Air Fryer cost?")
    assert r_simple["llm_calls"] == 0 and counter["i"] == 0

    # Non-trivial query uses max 2 LLM calls (route + synthesis)
    r_ai = mgr.ask("How did sales perform in Lahore?")
    assert r_ai["mode"] == "ai"
    assert r_ai["llm_calls"] == 2
    assert r_ai["tokens"]["total"] == 250

    # Repeated question MUST hit disk cache with 0 LLM calls and 0 tokens
    r_cached = mgr.ask("how did sales perform in lahore?")
    assert r_cached["cached"] is True
    assert r_cached["llm_calls"] == 0
    assert r_cached["tokens"]["total"] == 0
    assert counter["i"] == 2  # no extra API calls made


def test_unique_unmatched_batch_classification(tmp_path):
    seen = []

    def batch_fn(unique_texts):
        seen.append(unique_texts)
        return {t: "Delivery" for t in unique_texts}

    cls = ReviewClassifier()
    df = pd.DataFrame({
        "review_id": [1, 2, 3],
        "order_id": [10, 11, 12],
        "review_text": ["Mystery wording xyz", "Mystery wording xyz", "The casing cracked."],
    })
    out = cls.classify_frame(df, llm_batch_fn=batch_fn)
    assert len(seen) == 1  # single batch
    assert seen[0] == ["Mystery wording xyz"]  # unique unmatched only
    assert list(out["category"]) == ["Delivery", "Delivery", "Product Defect"]


# --- Input validation & Web endpoints ---

def test_empty_and_overlong_input(m):
    assert m.ask("")["error_code"] == "empty_input"
    assert m.ask("   ")["error_code"] == "empty_input"
    assert m.ask("a" * (MAX_QUESTION_LENGTH + 10))["error_code"] == "input_too_long"


def test_web_endpoints():
    from app import app
    c = app.test_client()

    r_home = c.get("/")
    assert r_home.status_code == 200
    html = r_home.get_data(as_text=True)
    assert "Dashboard" in html and "Reviews" in html and "Chat" in html

    r_health = c.get("/api/health")
    assert r_health.status_code == 200
    assert "api_key" not in r_health.get_data(as_text=True).lower()

    r_ask = c.post("/ask", json={"question": "Which product generated the highest revenue?"})
    assert r_ask.status_code == 200
    data = r_ask.get_json()
    assert "Cooler" in data["answer"] and "tokens" in data and "mode" in data

    assert c.post("/ask", json={}).status_code == 400
    assert c.post("/ask", json={"question": "   "}).status_code == 400
    assert c.post("/ask", json={"question": "x" * 501}).status_code == 400

    r_dash = c.get("/api/dashboard")
    assert r_dash.status_code == 200
    d = r_dash.get_json()
    assert round(d["summary"]["net_revenue"]) == 96_508_360
    assert len(d["charts"]) == 6

    r_rev = c.get("/api/reviews?category=Product+Defect&product=Earbuds")
    assert r_rev.status_code == 200
    rev_json = r_rev.get_json()
    assert rev_json["total"] == 37

    r_csv = c.get("/api/reviews/download?category=Billing")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.content_type
    lines = r_csv.get_data(as_text=True).strip().splitlines()
    assert len(lines) == 103  # 1 header + 102 Billing reviews
