"""Groq SDK + Manager + Chroma behaviour with stand-ins: no network/key/quota."""
import json, sys, types
from types import SimpleNamespace as NS
import pytest
from src import llm, rag
from src.agents import ManagerAgent
from src.analysis import load_data

def resp(text="ok", finish="stop"):
    return NS(choices=[NS(finish_reason=finish, message=NS(content=text))],
              usage=NS(prompt_tokens=30, completion_tokens=12, total_tokens=42))

class FakeSDK:
    def __init__(self, queue):
        self.queue, self.calls = list(queue), []
        self.chat = NS(completions=NS(create=self._create))
    def _create(self, **kw):
        self.calls.append(kw)
        item = self.queue.pop(0)
        if isinstance(item, Exception): raise item
        return item

def make(tmp_path, queue, key="test-key"):
    sdk, sleeps = FakeSDK(queue), []
    c = llm.GroqClient(api_key=key, model="test-model",
        client_factory=lambda k, t: sdk, sleep_fn=sleeps.append,
        log_path=tmp_path / "errors.log")
    return c, sdk, sleeps

MSG = [{"role": "user", "content": "hi"}]

def test_success_and_tokens(tmp_path):
    c, sdk, _ = make(tmp_path, [resp("done")])
    r = c.chat(MSG)
    assert r.ok and r.content == "done" and r.total_tokens == 42 and r.calls == 1
    assert sdk.calls[0]["model"] == "test-model"
    assert sdk.calls[0]["reasoning_effort"] == "low"
    assert sdk.calls[0]["include_reasoning"] is False

def test_missing_key(tmp_path):
    c, sdk, _ = make(tmp_path, [], key="")
    r = c.chat(MSG)
    assert not r.ok and r.error_code == "missing_key" and not sdk.calls

@pytest.mark.parametrize("queue,kw,code", [
    ([resp("")], {}, "empty_reply"),
    ([resp("x", finish="length")], {}, "truncated_reply"),
    ([resp("not json")], {"expect_json": True}, "invalid_json"),
    ([resp("[1]")], {"expect_json": True}, "invalid_json"),
    ([RuntimeError("boom")], {}, "unexpected_error"),
])
def test_error_codes(tmp_path, queue, kw, code):
    c, _, _ = make(tmp_path, queue)
    r = c.chat(MSG, **kw)
    assert not r.ok and r.error_code == code and "offline" in r.error_message

def test_json_success(tmp_path):
    c, _, _ = make(tmp_path, [resp('{"a": 1}')])
    assert c.chat(MSG, expect_json=True).parsed == {"a": 1}

class FakeRate(Exception):
    def __init__(self, retry="2", msg="rate limited"):
        super().__init__(msg)
        self.response = NS(headers={"retry-after": retry})

def test_short_rate_limit_retries_once(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RateLimitError", FakeRate)
    c, sdk, sleeps = make(tmp_path, [FakeRate("2"), resp("done")])
    r = c.chat(MSG)
    assert r.ok and r.content == "done" and len(sdk.calls) == 2 and sleeps == [2.0]

def test_long_rate_limit_no_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RateLimitError", FakeRate)
    c, sdk, sleeps = make(tmp_path, [FakeRate("600")])
    r = c.chat(MSG)
    assert r.error_code == "rate_limit_long" and len(sdk.calls) == 1 and not sleeps

def test_daily_limit_no_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RateLimitError", FakeRate)
    c, sdk, _ = make(tmp_path, [FakeRate("2", "requests per day exceeded")])
    assert c.chat(MSG).error_code == "daily_limit" and len(sdk.calls) == 1

def test_server_error_retries_then_fails(tmp_path, monkeypatch):
    class Fake5xx(Exception): pass
    monkeypatch.setattr(llm, "InternalServerError", Fake5xx)
    c, sdk, sleeps = make(tmp_path, [Fake5xx(), Fake5xx(), Fake5xx()])
    r = c.chat(MSG)
    assert r.error_code == "server_error" and len(sdk.calls) == 3 and sleeps == [0.5, 1.0]

def test_route_validation(tmp_path):
    route = {"agents": ["analyst"], "city": "lahore", "product": None, "month": None}
    c, sdk, _ = make(tmp_path, [resp(json.dumps(route))])
    r = c.route_question("q", ["Lahore"], ["Fan"], ["2024-01"])
    assert r.ok and r.parsed["city"] == "Lahore"
    assert sdk.calls[0]["response_format"]["json_schema"]["strict"] is True

def test_route_rejects_bad_values(tmp_path):
    route = {"agents": ["analyst"], "city": "Paris", "product": None, "month": None}
    c, _, _ = make(tmp_path, [resp(json.dumps(route))])
    assert c.route_question("q", ["Lahore"], [], []).error_code == "invalid_route"

def test_synthesize_rejects_fake_citation(tmp_path):
    c, _, _ = make(tmp_path, [resp("Refunds quick [Fake.txt#9].")])
    r = c.synthesize_answer("q", "findings", allowed_chunk_ids=["Billing_Policy.txt#1"])
    assert not r.ok and r.error_code == "invalid_citation"

@pytest.fixture(scope="module")
def manager():
    return ManagerAgent()

@pytest.fixture
def ai(manager, tmp_path):
    manager.cache = llm.AnswerCache(tmp_path / "cache.json")
    def setup(queue):
        c, sdk, _ = make(tmp_path, queue)
        manager.llm = c
        return sdk
    return setup

POLICY = "How long do approved refunds take?"
ROUTE_K = resp(json.dumps({"agents": ["knowledge"], "city": None, "product": None, "month": None}))

def test_cited_answer_accepted(ai, manager):
    src = manager.knowledge.run(POLICY)["citations"][0]["id"]
    sdk = ai([ROUTE_K, resp(f"Approved refunds take 5-7 business days [{src}].")])
    r = manager.ask(POLICY)
    assert r["mode"] == "ai" and r["tokens"]["total"] == 84 and r["llm_calls"] == 2 and r["sources"]

def test_fake_citation_falls_back_offline(ai, manager):
    ai([ROUTE_K, resp("Refunds take 5-7 days [Fake.txt#9].")])
    r = manager.ask(POLICY)
    assert r["mode"] == "offline" and r["error_code"] == "invalid_citation"
    assert "5-7 business days" in r["answer"]

def test_router_with_city_filter(ai, manager):
    route = {"agents": ["analyst"], "city": "Lahore", "product": None, "month": None}
    sdk = ai([resp(json.dumps(route)), resp("Lahore sales summary.")])
    r = manager.ask("How did we do in the Punjab capital?")
    assert r["mode"] == "ai" and "Data Analyst Agent" in r["trace"] and len(sdk.calls) == 2
    assert sdk.calls[0]["response_format"]["json_schema"]["strict"] is True

def test_invalid_router_falls_back(ai, manager):
    sdk = ai([resp("not json")])
    r = manager.ask("Tell me about the zebra")
    assert r["mode"] == "offline" and r["error_code"] == "invalid_json" and len(sdk.calls) == 1

def test_empty_route_rejected(ai, manager):
    route = {"agents": [], "city": None, "product": None, "month": None}
    ai([resp(json.dumps(route))])
    r = manager.ask("Who is the CEO?")
    assert r["mode"] == "offline" and "don't have enough information" in r["answer"]

def test_simple_metric_uses_no_tokens(ai, manager):
    sdk = ai([resp("x")])
    r = manager.ask("Which product generated the highest revenue?")
    assert r["tokens"]["total"] == 0 and not sdk.calls

@pytest.mark.parametrize("text,msg", [("", "Please enter"), ("   ", "Please enter"),
                                      (None, "Please enter"), ("x" * 501, "too long")])
def test_bad_input(manager, text, msg):
    assert msg in manager.ask(text)["answer"]

def test_missing_and_malformed_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="Required data file is missing"):
        load_data(tmp_path)
    (tmp_path / "orders.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_data(tmp_path)

def test_chroma_adapter(monkeypatch, tmp_path):
    class Collection:
        rows = {}
        def count(self): return len(self.rows)
        def add(self, ids, documents, metadatas): self.rows.update(zip(ids, metadatas))
        def query(self, query_texts, n_results, include):
            ids = list(self.rows)[:n_results]
            return {"ids": [ids], "metadatas": [[self.rows[i] for i in ids]],
                    "distances": [[0.2] * len(ids)], "documents": [["doc"] * len(ids)]}
    class PersistentClient:
        def __init__(self, path): pass
        def get_collection(self, name, embedding_function): raise Exception("missing")
        def delete_collection(self, name): pass
        def create_collection(self, name, embedding_function, metadata):
            assert metadata["hnsw:space"] == "cosine"
            return Collection()
    monkeypatch.setattr(rag, "chromadb", NS(PersistentClient=PersistentClient))
    store = rag.VectorStore(db_path=tmp_path / "db", embedding_fn=lambda texts: [[0.0]] * len(texts))
    hit = store.search("refund", k=2)[0]
    assert store.count() == len(rag.chunk_documents())
    assert hit["score"] == pytest.approx(0.8)
    assert {"id", "source", "title", "text"} <= set(hit)


