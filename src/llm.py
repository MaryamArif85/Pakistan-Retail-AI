"""Groq LLM layer for routing, grounded wording, recommendations, and caching.

Uses official `groq` SDK with `openai/gpt-oss-120b` by default.
Designed for Groq free-plan limits (10 RPM, 100 RPD, 8K TPM, 200K TPD):
- At most 2 LLM calls per question
- reasoning_effort="low", include_reasoning=False, tight max_completion_tokens
- Static system prompts placed first for prompt caching
- On-disk cache keyed by normalized question + data version + model
- Strict validation of Structured Outputs and [file#chunk] citations
- Graceful fallback to offline answer on every error; never logs secrets
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    GroqError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)

from .analysis import OUT
from .classifier import CATEGORIES

load_dotenv(override=False)

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_TIMEOUT = 20.0
MAX_RETRY_AFTER_SECONDS = 10.0
MAX_5XX_RETRIES = 2
MAX_CALLS_PER_QUESTION = 2
ALLOWED_AGENTS = ("analyst", "classification", "knowledge", "recommendation")

CACHE_PATH = OUT / "llm_cache.json"
ERROR_LOG_PATH = OUT / "errors.log"

CITATION_RE = re.compile(r"\[([^\]#\s]+#\d+)\]")
SECRET_RE = re.compile(r"gsk_[A-Za-z0-9_-]+")

ROUTER_SYSTEM_PROMPT = (
    "You route retail analytics, review classification, policy Q&A, and "
    "recommendation questions to specialist agents. Return strict JSON only. "
    "Select only agents needed. Set filter fields to null when not mentioned."
)

SYNTH_SYSTEM_PROMPT = (
    "You are a retail assistant. Answer concisely using ONLY the provided "
    "computed findings and policy excerpts. Never invent numbers, facts, or "
    "citations. Keep every number exact and preserve [file#chunk] citations "
    "verbatim when referencing policies. Do not cite any ID not in the input. "
    "Never use markdown tables or pipe characters. Use short bullet lists instead."
)

CLASSIFY_SYSTEM_PROMPT = (
    "Classify each retail customer review into exactly one allowed category. "
    "Return strict JSON matching the schema. Complaint categories override praise."
)


@dataclass
class LLMResult:
    ok: bool
    content: str = ""
    parsed: dict | None = None
    error_code: str | None = None
    error_message: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    citations_invalid: list = field(default_factory=list)


def get_model_name():
    return (os.getenv("GROQ_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_api_key():
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    return key or None


def get_timeout():
    raw = os.getenv("GROQ_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT))
    try:
        val = float(raw)
        return max(2.0, min(val, 60.0))
    except ValueError:
        return DEFAULT_TIMEOUT


def _redact(text):
    msg = str(text)
    key = get_api_key()
    if key and len(key) >= 6:
        msg = msg.replace(key, "[REDACTED]")
    return SECRET_RE.sub("[REDACTED]", msg)


def log_error(code, detail, log_path=ERROR_LOG_PATH):
    """Append a single redacted error line to the log file."""
    try:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clean = _redact(detail).replace("\r", " ").replace("\n", " ")[:400]
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{ts} [{code}] {clean}\n")
    except OSError:
        pass


def _parse_retry_after(err):
    resp = getattr(err, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _is_daily_limit(err):
    text = str(err).lower()
    markers = ("per day", "tokens per day", "requests per day", "rpd", "tpd", "daily limit", "daily quota")
    return any(m in text for m in markers)


def _is_model_unavailable(err):
    text = str(err).lower()
    return any(m in text for m in ("model_not_found", "model does not exist", "decommissioned", "unavailable"))


def extract_citations(text):
    return CITATION_RE.findall(str(text or ""))


def validate_citations(text, allowed_ids):
    """Return (valid, invalid_list). Every [file#chunk] in text must be in allowed_ids."""
    allowed = set(allowed_ids or [])
    cited = extract_citations(text)
    invalid = [c for c in cited if c not in allowed]
    return len(invalid) == 0, invalid


class AnswerCache:
    """Disk JSON cache keyed by normalized question + data version + model."""

    def __init__(self, path=CACHE_PATH):
        self.path = Path(path)
        self._data = self._load()

    def _load(self):
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, ValueError) as exc:
            log_error("cache_read_error", str(exc))
            return {}

    def _save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            log_error("cache_write_error", str(exc))

    @staticmethod
    def make_key(question, data_ver, model):
        norm = " ".join(str(question).lower().split())
        raw = f"{model}|{data_ver}|{norm}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def get(self, question, data_ver, model):
        entry = self._data.get(self.make_key(question, data_ver, model))
        if isinstance(entry, dict) and entry.get("answer"):
            return entry
        return None

    def set(self, question, data_ver, model, payload):
        if not isinstance(payload, dict) or not payload.get("answer"):
            return
        self._data[self.make_key(question, data_ver, model)] = payload
        # Keep cache bounded so disk file stays tidy
        if len(self._data) > 500:
            oldest_key = next(iter(self._data))
            del self._data[oldest_key]
        self._save()


def _make_client(api_key, timeout):
    # Disable SDK internal retries so our explicit 429/5xx policy governs behavior.
    return Groq(api_key=api_key, timeout=timeout, max_retries=0)


def _usage_tokens(response):
    usage = getattr(response, "usage", None)
    if not usage:
        return 0, 0, 0
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", prompt + completion) or (prompt + completion))
    return prompt, completion, total


class GroqClient:
    """Thin wrapper around the official Groq SDK with strict error handling."""

    def __init__(self, api_key=None, model=None, timeout=None, client_factory=None,
                 sleep_fn=time.sleep, log_path=ERROR_LOG_PATH):
        self._explicit_key = api_key
        self._explicit_model = model
        self._explicit_timeout = timeout
        self._client_factory = client_factory or _make_client
        self._sleep = sleep_fn
        self._log_path = log_path

    @property
    def model(self):
        return self._explicit_model or get_model_name()

    @property
    def api_key(self):
        return self._explicit_key if self._explicit_key is not None else get_api_key()

    @property
    def timeout(self):
        return self._explicit_timeout if self._explicit_timeout is not None else get_timeout()

    def is_configured(self):
        return bool(self.api_key)

    def _fail(self, code, message, detail=None, calls=0):
        log_error(code, detail or message, log_path=self._log_path)
        return LLMResult(ok=False, error_code=code, error_message=message, calls=calls)

    def chat(self, messages, max_completion_tokens=400, response_format=None, expect_json=False):
        key = self.api_key
        if not key:
            return self._fail(
                "missing_key",
                "Groq API key is not configured. Showing offline answer.",
                "GROQ_API_KEY missing",
                calls=0,
            )

        try:
            client = self._client_factory(key, self.timeout)
        except Exception as exc:
            return self._fail("init_error", "Could not initialize Groq client. Showing offline answer.", str(exc))

        kwargs = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": "low",
            "include_reasoning": False,
            "max_completion_tokens": int(max_completion_tokens),
            "temperature": 0.1 if expect_json else 0.2,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        rate_retried = False
        server_retries = 0
        calls_made = 0

        while True:
            calls_made += 1
            try:
                response = client.chat.completions.create(**kwargs)
            except AuthenticationError as exc:
                return self._fail(
                    "auth_error",
                    "Invalid Groq API key (401). Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except RateLimitError as exc:
                if _is_daily_limit(exc):
                    return self._fail(
                        "daily_limit",
                        "Daily Groq quota reached. Showing offline answer.",
                        str(exc),
                        calls=calls_made,
                    )
                retry_after = _parse_retry_after(exc)
                if retry_after is not None and retry_after > MAX_RETRY_AFTER_SECONDS:
                    return self._fail(
                        "rate_limit_long",
                        f"Groq rate limit active (retry after {int(round(retry_after))}s). Showing offline answer.",
                        str(exc),
                        calls=calls_made,
                    )
                if not rate_retried:
                    rate_retried = True
                    wait = max(retry_after if retry_after is not None else 1.0, 0.2)
                    self._sleep(min(wait, MAX_RETRY_AFTER_SECONDS))
                    continue
                return self._fail(
                    "rate_limit",
                    "Groq rate limit reached (429). Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except APITimeoutError as exc:
                return self._fail(
                    "timeout",
                    "Groq request timed out. Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except APIConnectionError as exc:
                return self._fail(
                    "network_error",
                    "Network error while contacting Groq. Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except InternalServerError as exc:
                if server_retries < MAX_5XX_RETRIES:
                    backoff = 0.5 * (2 ** server_retries)
                    server_retries += 1
                    self._sleep(backoff)
                    continue
                return self._fail(
                    "server_error",
                    "Groq service is temporarily unavailable (5xx). Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except NotFoundError as exc:
                return self._fail(
                    "model_unavailable",
                    f"Groq model '{self.model}' is unavailable (404). Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except BadRequestError as exc:
                if _is_model_unavailable(exc):
                    return self._fail(
                        "model_unavailable",
                        f"Groq model '{self.model}' is unavailable. Showing offline answer.",
                        str(exc),
                        calls=calls_made,
                    )
                return self._fail(
                    "bad_request",
                    "Groq rejected the request (400). Showing offline answer.",
                    str(exc),
                    calls=calls_made,
                )
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status == 401:
                    return self._fail("auth_error", "Invalid Groq API key (401). Showing offline answer.", str(exc), calls=calls_made)
                if status == 429:
                    if _is_daily_limit(exc):
                        return self._fail("daily_limit", "Daily Groq quota reached. Showing offline answer.", str(exc), calls=calls_made)
                    return self._fail("rate_limit", "Groq rate limit reached (429). Showing offline answer.", str(exc), calls=calls_made)
                if status == 404 or _is_model_unavailable(exc):
                    return self._fail("model_unavailable", f"Groq model '{self.model}' is unavailable. Showing offline answer.", str(exc), calls=calls_made)
                if status == 400:
                    return self._fail("bad_request", "Groq rejected the request (400). Showing offline answer.", str(exc), calls=calls_made)
                if status and status >= 500:
                    if server_retries < MAX_5XX_RETRIES:
                        backoff = 0.5 * (2 ** server_retries)
                        server_retries += 1
                        self._sleep(backoff)
                        continue
                    return self._fail("server_error", "Groq service is temporarily unavailable (5xx). Showing offline answer.", str(exc), calls=calls_made)
                return self._fail("api_status_error", "Groq returned an error. Showing offline answer.", str(exc), calls=calls_made)
            except GroqError as exc:
                return self._fail("groq_error", "Groq API error. Showing offline answer.", str(exc), calls=calls_made)
            except Exception as exc:
                return self._fail("unexpected_error", "Unexpected LLM error. Showing offline answer.", f"{type(exc).__name__}: {exc}", calls=calls_made)

            # Parse response safely
            choices = getattr(response, "choices", None) or []
            if not choices:
                return self._fail("empty_reply", "Groq returned an empty reply. Showing offline answer.", "No choices", calls=calls_made)
            choice = choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            message = getattr(choice, "message", None)
            content = (getattr(message, "content", None) or "").strip()
            prompt_t, comp_t, total_t = _usage_tokens(response)

            if finish_reason == "length":
                res = self._fail(
                    "truncated_reply",
                    "Groq reply was truncated before finishing. Showing offline answer.",
                    f"finish_reason=length max_completion_tokens={max_completion_tokens}",
                    calls=calls_made,
                )
                res.prompt_tokens, res.completion_tokens, res.total_tokens = prompt_t, comp_t, total_t
                return res

            if not content:
                res = self._fail(
                    "empty_reply",
                    "Groq returned an empty reply. Showing offline answer.",
                    "Blank message content",
                    calls=calls_made,
                )
                res.prompt_tokens, res.completion_tokens, res.total_tokens = prompt_t, comp_t, total_t
                return res

            parsed = None
            if expect_json:
                try:
                    parsed = json.loads(content)
                except ValueError as exc:
                    res = self._fail(
                        "invalid_json",
                        "Groq returned invalid JSON. Showing offline answer.",
                        str(exc),
                        calls=calls_made,
                    )
                    res.prompt_tokens, res.completion_tokens, res.total_tokens = prompt_t, comp_t, total_t
                    return res
                if not isinstance(parsed, dict):
                    res = self._fail(
                        "invalid_json",
                        "Groq returned unexpected JSON structure. Showing offline answer.",
                        "Root JSON is not an object",
                        calls=calls_made,
                    )
                    res.prompt_tokens, res.completion_tokens, res.total_tokens = prompt_t, comp_t, total_t
                    return res

            return LLMResult(
                ok=True,
                content=content,
                parsed=parsed,
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=total_t,
                calls=calls_made,
            )

    def route_question(self, question, allowed_cities, allowed_products, allowed_months):
        """One strict Structured Outputs call returning agents + optional filters."""
        schema = {
            "type": "object",
            "properties": {
                "agents": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(ALLOWED_AGENTS)},
                },
                "city": {"type": ["string", "null"]},
                "product": {"type": ["string", "null"]},
                "month": {"type": ["string", "null"]},
            },
            "required": ["agents", "city", "product", "month"],
            "additionalProperties": False,
        }
        user_payload = (
            f"Question: {question}\n"
            f"Allowed agents: {', '.join(ALLOWED_AGENTS)}\n"
            f"Cities: {', '.join(allowed_cities)}\n"
            f"Products: {', '.join(allowed_products)}\n"
            f"Months: {', '.join(allowed_months)}"
        )
        res = self.chat(
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            max_completion_tokens=260,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "manager_route",
                    "strict": True,
                    "schema": schema,
                },
            },
            expect_json=True,
        )
        if not res.ok:
            return res

        valid, reason = validate_route(res.parsed, allowed_cities, allowed_products, allowed_months)
        if not valid:
            fail = self._fail(
                "invalid_route",
                "Groq returned invalid routing values. Showing offline answer.",
                reason,
                calls=res.calls,
            )
            fail.prompt_tokens = res.prompt_tokens
            fail.completion_tokens = res.completion_tokens
            fail.total_tokens = res.total_tokens
            return fail
        res.parsed = valid
        return res

    def synthesize_answer(self, question, findings_text, allowed_chunk_ids=None, max_completion_tokens=550):
        """Word a grounded answer or recommendations from computed findings + top chunks."""
        allowed = list(allowed_chunk_ids or [])
        user_prompt = f"Question: {question}\n\nFindings:\n{findings_text}"
        if allowed:
            user_prompt += f"\n\nAllowed citation IDs: {', '.join(allowed)}"
        res = self.chat(
            messages=[
                {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_completion_tokens=max_completion_tokens,
            expect_json=False,
        )
        if not res.ok:
            return res

        res.content = res.content.replace("\u3010", "[").replace("\u3011", "]")
        ok_cite, bad = validate_citations(res.content, allowed)
        if not ok_cite:
            fail = self._fail(
                "invalid_citation",
                "Groq cited a source that was not retrieved. Showing offline answer.",
                f"Unexpected citations: {bad}",
                calls=res.calls,
            )
            fail.prompt_tokens = res.prompt_tokens
            fail.completion_tokens = res.completion_tokens
            fail.total_tokens = res.total_tokens
            fail.citations_invalid = bad
            return fail
        return res

    def classify_unique_unmatched(self, unique_texts):
        """Optional single-batch classification for unique unmatched review texts only."""
        texts = [str(t).strip() for t in (unique_texts or []) if str(t).strip()]
        if not texts:
            return {}
        # Deduplicate while preserving order
        unique = list(dict.fromkeys(texts))
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "category": {"type": "string", "enum": list(CATEGORIES)},
                        },
                        "required": ["index", "category"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        }
        lines = "\n".join(f"{i}: {t}" for i, t in enumerate(unique))
        res = self.chat(
            messages=[
                {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Allowed categories: {', '.join(CATEGORIES)}\n\nReviews:\n{lines}"},
            ],
            max_completion_tokens=min(900, 120 + 25 * len(unique)),
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "review_batch",
                    "strict": True,
                    "schema": schema,
                },
            },
            expect_json=True,
        )
        if not res.ok or not res.parsed:
            return {}
        mapping = {}
        for item in res.parsed.get("items", []):
            if not isinstance(item, dict):
                continue
            idx, cat = item.get("index"), item.get("category")
            if isinstance(idx, int) and 0 <= idx < len(unique) and cat in CATEGORIES:
                mapping[unique[idx]] = cat
        return mapping


def validate_route(data, allowed_cities, allowed_products, allowed_months):
    """Validate structured manager output against allowed agents and filter values."""
    if not isinstance(data, dict):
        return None, "route is not an object"
    agents = data.get("agents")
    if not isinstance(agents, list) or not agents:
        return None, "agents must be a non-empty list"
    clean_agents = []
    for a in agents:
        if not isinstance(a, str) or a not in ALLOWED_AGENTS:
            return None, f"disallowed agent: {a!r}"
        if a not in clean_agents:
            clean_agents.append(a)

    city_map = {c.lower(): c for c in allowed_cities}
    prod_map = {p.lower(): p for p in allowed_products}
    month_map = {m.lower(): m for m in allowed_months}

    def _check_opt(val, allowed_map, field_name):
        if val is None or val == "":
            return None, None
        if not isinstance(val, str):
            return None, f"{field_name} must be string or null"
        hit = allowed_map.get(val.strip().lower())
        if hit is None:
            return None, f"disallowed {field_name}: {val!r}"
        return hit, None

    city, err = _check_opt(data.get("city"), city_map, "city")
    if err:
        return None, err
    product, err = _check_opt(data.get("product"), prod_map, "product")
    if err:
        return None, err
    month, err = _check_opt(data.get("month"), month_map, "month")
    if err:
        return None, err

    return {
        "agents": clean_agents,
        "city": city,
        "product": product,
        "month": month,
    }, None
