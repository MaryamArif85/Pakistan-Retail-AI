"""Task 3: Manager, Data Analyst, Classification, Knowledge and Recommendation agents.

Python computes every number. Groq LLM is used only for structured routing on
non-trivial questions and wording/recommendations from computed findings + top 3
retrieved policy chunks (max 2 LLM calls per question, 0 for simple rules/cache).
"""
import re

from . import analysis as A
from .classifier import ReviewClassifier, defect_rates
from .llm import AnswerCache, GroqClient, MAX_CALLS_PER_QUESTION
from .rag import KnowledgeAgent, VectorStore

MAX_QUESTION_LENGTH = 500

MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]


def pkr(x):
    return f"PKR {x:,.0f}"


def _empty_tokens():
    return {"prompt": 0, "completion": 0, "total": 0}


class DataAnalystAgent:
    name = "Data Analyst Agent"

    def __init__(self, orders):
        self.orders = orders

    def run(self, query, filters=None):
        q = query.lower()
        o = self._filter(q, filters=filters)
        scope = o.attrs.get("scope", "")
        if A.completed(o).empty:
            return f"There are no completed orders{scope}."
        low = bool(re.search(r"lowest|least|worst|bottom|fewest", q))
        if "return" in q or "cancel" in q:
            status = "Returned" if "return" in q else "Cancelled"
            rate = (o.status.eq(status).groupby(o.product_name).mean() * 100).sort_values(ascending=low)
            return f"{status} order rate by product{scope}:\n" + "\n".join(
                f"- {n}: {v:.1f}%" for n, v in rate.head(5).items())
        if re.search(r"month|trend|over time", q):
            t = A.monthly_trend(o)
            lines = [
                f"- {m}: {pkr(r.net_revenue)}" + (
                    "" if r.change_pct != r.change_pct else f" ({r.change_pct:+.1f}%)"
                )
                for m, r in t.iterrows()
            ]
            return f"Monthly net revenue{scope}:\n" + "\n".join(lines)
        for word, col in (
            ("city", "city"), ("cities", "city"), ("channel", "channel"),
            ("categor", "category"), ("product", "product_name"),
        ):
            if word in q:
                t = A.revenue_by(o, col).sort_values("units" if "unit" in q else "net_revenue", ascending=low)
                name, row = t.index[0], t.iloc[0]
                measure = "units sold" if "unit" in q else "net revenue"
                rank = "\n".join(
                    f"- {n}: {pkr(r.net_revenue)} ({int(r.units):,} units)"
                    for n, r in t.head(5).iterrows()
                )
                return (
                    f"{name} had the {'lowest' if low else 'highest'} {measure}{scope}: "
                    + (
                        f"{int(row.units):,} units, earning {pkr(row.net_revenue)}."
                        if "unit" in q
                        else f"{pkr(row.net_revenue)} from {int(row.units):,} units."
                    )
                    + f"\n{rank}"
                )
        s = A.summary(o)
        return (
            f"Net revenue after discounts{scope}: {pkr(s['net_revenue'])} from {s['completed_orders']:,} "
            f"completed orders (average {pkr(s['avg_order_value'])}). Return rate "
            f"{s['return_rate_pct']:.1f}%, cancellation rate {s['cancel_rate_pct']:.1f}%."
        )

    def _filter(self, q, filters=None):
        """Apply explicit LLM-validated filters or city/channel/product/month named in query."""
        o, scope = self.orders, []
        filters = filters or {}

        used_city = filters.get("city")
        used_product = filters.get("product")
        used_month = filters.get("month")

        if used_city:
            o = o[o["city"] == used_city]
            scope.append(used_city)
        if used_product:
            o = o[o["product_name"] == used_product]
            scope.append(used_product)
        if used_month:
            o = o[o["month"] == used_month]
            scope.append(used_month)

        if not (used_city or used_product or used_month):
            for col in ("city", "channel", "product_name", "category"):
                for value in sorted(self.orders[col].unique()):
                    if re.search(rf"\b{re.escape(value.lower())}\b", q):
                        o = o[o[col] == value]
                        scope.append(value)
            for i, name in enumerate(MONTH_NAMES, 1):
                if re.search(rf"\b(in|for|during) {name}\b" if name == "may" else rf"\b{name}\b", q):
                    o = o[o.order_date.dt.month == i]
                    scope.append(name.title())
        o = o.copy()
        o.attrs["scope"] = f" for {', '.join(scope)}" if scope else ""
        return o


class ClassificationAgent:
    name = "Classification Agent"

    def __init__(self, orders, reviews):
        self.classifier = ReviewClassifier()
        self.classified = self.classifier.classify_frame(reviews)
        self.orders = orders
        self.rates = defect_rates(self.classified, orders)

    def run(self, query, filters=None):
        q = query.lower()
        quoted = re.search(r"classify[^\"']*[\"'](.+)[\"']", query, re.I)
        if quoted:
            return f"Category: {self.classifier.classify(quoted[1])[0]}"
        if "defect" in q:
            low = bool(re.search(r"lowest|least|fewest", q))
            by_count = self.rates.sort_values("defects", ascending=low)
            by_rate = self.rates.sort_values("defects_per_100_orders", ascending=low)
            word = "fewest" if low else "most"
            return (
                f"{by_count.index[0]} received the {word} defect complaints: "
                f"{int(by_count.defects.iloc[0])}. By rate, {by_rate.index[0]} is "
                f"{'lowest' if low else 'highest'} at {by_rate.defects_per_100_orders.iloc[0]:.1f} "
                "per 100 completed orders.\n"
                + "\n".join(
                    f"- {n}: {int(r.defects)} complaints, {r.defects_per_100_orders:.1f} per 100 orders"
                    for n, r in by_rate.head(5).iterrows()
                )
            )
        counts = self.classified.category.value_counts()
        total = len(self.classified)
        lines = [f"Review categories ({total:,} reviews):"]
        for cat, n in counts.items():
            top = self.classified[self.classified.category == cat].review_text.value_counts().head(2)
            lines.append(
                f"- {cat}: {n} ({n / total:.0%}). Most common: "
                + "; ".join(f'"{t}" ({c})' for t, c in top.items())
            )
        return "\n".join(lines)


class RecommendationAgent:
    name = "Recommendation Agent"

    ACTIONS = {
        "Delivery": (
            "Fix courier tracking and address checks; escalate delayed orders.",
            "delayed orders escalated to the courier team",
        ),
        "Product Defect": (
            "Inspect supplier quality for the worst products and offer replacement inside the window.",
            "manufacturing defects replacement repair warranty",
        ),
        "Billing": (
            "Reconcile duplicate charges and invoices; track refunds against the deadline.",
            "refunds business days duplicate charges transaction references",
        ),
        "Order Fulfillment": (
            "Add a packing check (item, colour, accessories) before dispatch.",
            "missing or incorrect products reported within 48 hours",
        ),
    }

    def __init__(self, classification, store, orders):
        self.cls, self.store, self.orders = classification, store, orders

    def priorities(self):
        """Score = mean of revenue, defect rate and return rate, each scaled to its maximum."""
        t = self.cls.rates[["defects", "defects_per_100_orders"]].copy()
        t["net_revenue"] = A.revenue_by(self.orders, "product_name").net_revenue
        t["return_rate_pct"] = self.orders.status.eq("Returned").groupby(self.orders.product_name).mean() * 100
        cols = ["net_revenue", "defects_per_100_orders", "return_rate_pct"]
        t["priority_score"] = (t[cols] / t[cols].max()).mean(axis=1) * 100
        return t.sort_values("priority_score", ascending=False)

    def run(self, query, filters=None):
        lines = ["Investigate these products first (equal weight on revenue, defect rate, return rate):"]
        for i, (n, r) in enumerate(self.priorities().head(3).iterrows(), 1):
            lines.append(
                f"{i}. {n}: {pkr(r.net_revenue)} revenue, {r.defects_per_100_orders:.1f} defect "
                f"complaints per 100 orders, {r.return_rate_pct:.1f}% returned"
            )
        if not re.search(r"complain|improve|recommend|feedback|review", query.lower()):
            return {
                "answer": "\n".join(lines),
                "sources": [],
                "citations": [],
                "supported": True,
                "needs_synthesis": False,
            }

        lines.append("\nImprovements, ordered by complaint volume:")
        counts = self.cls.classified.category.value_counts()
        citations = []
        seen_ids = set()
        for cat, n in counts.items():
            if cat not in self.ACTIONS:
                continue
            action, search = self.ACTIONS[cat]
            hits = self.store.search(search, k=1) if self.store else []
            if hits:
                hit = hits[0]
                lines.append(f"- {cat} ({n} complaints): {action}\n  Policy: {hit['text']} [{hit['id']}]")
                if hit["id"] not in seen_ids:
                    citations.append(hit)
                    seen_ids.add(hit["id"])
            else:
                lines.append(f"- {cat} ({n} complaints): {action}")

        # Cap citations passed to LLM synthesis to top 3 chunks to conserve tokens
        # while preserving all offline policy references in the fallback text.
        compact_citations = citations[:3]
        compact_lines = lines[:4]
        compact_lines.append("\nComplaint counts & top retrieved policy chunks:")
        for cat, n in counts.items():
            if cat in self.ACTIONS:
                compact_lines.append(f"- {cat}: {n} complaints")
        for c in compact_citations:
            compact_lines.append(f"- [{c['id']}] {c['text']}")

        return {
            "answer": "\n".join(lines),
            "findings": "\n".join(compact_lines),
            "sources": [c["id"] for c in citations],
            "citations": citations,
            "synthesis_citations": compact_citations,
            "supported": True,
            "needs_synthesis": True,
        }


class ManagerAgent:
    name = "Manager Agent"

    def __init__(self, llm_client=None, cache=None, store=None, data_dir=A.DATA):
        orders, _, reviews, self.log = A.load_data(data_dir)
        self.data_ver = A.data_version(data_dir)
        store = store if store is not None else VectorStore()
        self.store = store
        self.analyst = DataAnalystAgent(orders)
        self.classification = ClassificationAgent(orders, reviews)
        self.knowledge = KnowledgeAgent(store)
        self.recommendation = RecommendationAgent(self.classification, store, orders)
        self.llm = llm_client if llm_client is not None else GroqClient()
        self.cache = cache if cache is not None else AnswerCache()

        self.allowed_cities = sorted(orders["city"].unique().tolist())
        self.allowed_products = sorted(orders["product_name"].unique().tolist())
        self.allowed_months = sorted(orders["month"].unique().tolist())
        self._agent_map = {
            "analyst": self.analyst,
            "classification": self.classification,
            "knowledge": self.knowledge,
            "recommendation": self.recommendation,
        }

    def route(self, query):
        """Deterministic rule-based routing."""
        q = query.lower()
        if re.search(r"recommend|improve|investigate|priorit|what should (we|management|the company)|management", q):
            return [self.recommendation]
        policy = re.search(
            r"policy|warranty|refund|return an?\b|can (a |the )?(customer|i)\b|replace|"
            r"how long|deliver\w* (take|time)|price of|how much (is|does)|report",
            q,
        )
        if policy and not re.search(r"revenue|sales|rate\b|highest|most|trend", q):
            return [self.knowledge]
        if re.search(r"complain|defect|review|feedback|classify", q):
            return [self.classification]
        if re.search(r"revenue|sales|sold|selling|orders?\b|trend|month|units|return|cancel|perform", q):
            return [self.analyst]
        return [self.knowledge]

    def _is_zero_call_query(self, query):
        """True when rules handle the question cleanly with 0 LLM tokens."""
        q = query.lower().strip()
        # Price / cost lookups
        if re.search(r"\b(price of|how much (is|does)|cost of)\b", q):
            return True
        # Simple single-metric questions (unless asking for recommendations/analysis)
        if re.search(r"recommend|improve|analy[sz]e|strategy|action plan|why|compare.*policy", q):
            return False
        if re.search(
            r"^(which|what) (product|city|category|channel|month) (generated|had|received|has|got) the "
            r"(highest|lowest|most|fewest|least)\b",
            q,
        ):
            return True
        if re.search(r"^(what is|show|give me) (the )?(total |net |monthly )?(revenue|sales|trend|refund policy|return policy|warranty)", q):
            return True
        if re.search(r"^can (a |the )?customer replace (a )?defective .+ after .+ days?\??$", q):
            return True
        return False

    def ask(self, query):
        if query is None or not str(query).strip():
            return {
                "answer": "Please enter a question about sales, customer reviews, or company policies.",
                "trace": [self.name],
                "mode": "offline",
                "cached": False,
                "fallback_reason": None,
                "error_code": "empty_input",
                "citations": [],
                "sources": [],
                "supported": False,
                "tokens": _empty_tokens(),
                "llm_calls": 0,
                "model": self.llm.model,
            }

        question = str(query).strip()
        if len(question) > MAX_QUESTION_LENGTH:
            return {
                "answer": f"Your question is too long ({len(question)} characters). Please keep it under {MAX_QUESTION_LENGTH} characters.",
                "trace": [self.name],
                "mode": "offline",
                "cached": False,
                "fallback_reason": None,
                "error_code": "input_too_long",
                "citations": [],
                "sources": [],
                "supported": False,
                "tokens": _empty_tokens(),
                "llm_calls": 0,
                "model": self.llm.model,
            }

        model = self.llm.model

        # 1. Disk cache lookup (0 LLM calls)
        cached = self.cache.get(question, self.data_ver, model)
        if cached is not None:
            out = dict(cached)
            out["cached"] = True
            out["tokens"] = _empty_tokens()
            out["llm_calls"] = 0
            out["fallback_reason"] = None
            out["error_code"] = None
            return out

        tokens = _empty_tokens()
        calls_used = 0
        fallback_reason = None
        error_code = None
        filters = None

        zero_call = self._is_zero_call_query(question)
        use_llm = self.llm.is_configured() and not zero_call

        # 2. Route: deterministic rules for simple/offline queries, or 1 LLM Structured Output call
        needs_llm_routing = use_llm and not re.search(
            r"recommend|improve|analy[sz]e.*complain|investigate.*first", question.lower()
        )
        if needs_llm_routing and calls_used < MAX_CALLS_PER_QUESTION:
            route_res = self.llm.route_question(
                question,
                self.allowed_cities,
                self.allowed_products,
                self.allowed_months,
            )
            calls_used += route_res.calls
            tokens["prompt"] += route_res.prompt_tokens
            tokens["completion"] += route_res.completion_tokens
            tokens["total"] += route_res.total_tokens
            if route_res.ok and route_res.parsed:
                agents = [self._agent_map[a] for a in route_res.parsed["agents"]]
                filters = {
                    "city": route_res.parsed.get("city"),
                    "product": route_res.parsed.get("product"),
                    "month": route_res.parsed.get("month"),
                }
            else:
                agents = self.route(question)
                fallback_reason = route_res.error_message
                error_code = route_res.error_code
        else:
            agents = self.route(question)

        # 3. Execute specialist Python agents
        raw_results = []
        for agent in agents:
            if agent is self.knowledge:
                raw_results.append(agent.run(question))
            else:
                raw_results.append(agent.run(question, filters=filters))

        draft_parts = []
        findings_parts = []
        all_citations = []
        synth_citations = []
        seen_cids = set()
        seen_synth = set()
        supported = True
        needs_synthesis = False

        for r in raw_results:
            if isinstance(r, dict):
                draft_parts.append(r["answer"])
                findings_parts.append(r.get("findings", r["answer"]))
                if not r.get("supported", True):
                    supported = False
                if r.get("needs_synthesis", False):
                    needs_synthesis = True
                for c in r.get("citations", []):
                    if c["id"] not in seen_cids:
                        all_citations.append(c)
                        seen_cids.add(c["id"])
                for c in r.get("synthesis_citations", r.get("citations", [])):
                    if c["id"] not in seen_synth and len(synth_citations) < 3:
                        synth_citations.append(c)
                        seen_synth.add(c["id"])
            else:
                draft_parts.append(str(r))
                findings_parts.append(str(r))

        draft = "\n\n".join(draft_parts)
        findings_text = "\n\n".join(findings_parts)

        trace = [self.name]
        if any(a is self.recommendation for a in agents):
            trace += [self.analyst.name, self.classification.name, self.knowledge.name, self.recommendation.name]
        else:
            for a in agents:
                if a.name not in trace:
                    trace.append(a.name)

        # 4. Decide whether to call synthesis LLM (strictly capped at 2 total calls, skipped on refusal)
        final_answer = draft
        mode = "offline"
        should_synthesize = (
            use_llm
            and supported
            and calls_used < MAX_CALLS_PER_QUESTION
            and error_code is None
            and (needs_synthesis or needs_llm_routing or len(agents) > 1)
        )
        if should_synthesize:
            # Allow citations from the compact top-3 synthesis pool (or full retrieved pool if offline text had them)
            allowed_ids = [c["id"] for c in (synth_citations if needs_synthesis else all_citations[:3])]
            synth_res = self.llm.synthesize_answer(
                question,
                findings_text,
                allowed_chunk_ids=allowed_ids,
                max_completion_tokens=900,
            )
            calls_used += synth_res.calls
            tokens["prompt"] += synth_res.prompt_tokens
            tokens["completion"] += synth_res.completion_tokens
            tokens["total"] += synth_res.total_tokens
            if synth_res.ok:
                final_answer = synth_res.content
                mode = "ai"
            else:
                final_answer = draft
                mode = "offline"
                fallback_reason = synth_res.error_message
                error_code = synth_res.error_code

        payload = {
            "answer": final_answer,
            "trace": trace,
            "mode": mode,
            "cached": False,
            "fallback_reason": fallback_reason,
            "error_code": error_code,
            "citations": all_citations,
            "sources": [c["id"] for c in all_citations],
            "supported": supported,
            "tokens": tokens,
            "llm_calls": calls_used,
            "model": model,
        }

        # Cache only clean supported AI responses on disk
        if mode == "ai" and supported:
            self.cache.set(question, self.data_ver, model, payload)

        return payload
