"""Task 2: chunking, local embeddings, ChromaDB vector store, cited retrieval.

Uses chromadb.PersistentClient with cosine distance and ChromaDB's local
default embedding model (ONNX all-MiniLM-L6-v2). Zero Groq tokens are used
for embedding. The model downloads once on first run.
"""
import hashlib
import os
from pathlib import Path
import re

try:
    import chromadb
    from chromadb.utils import embedding_functions
except ImportError:  # slim deploy (Vercel): TF-IDF retrieval, same interface
    chromadb = None
    embedding_functions = None
from .tfidf import TfidfIndex

from .analysis import DATA, OUT

CHUNKER_VERSION = "v2-chromadb-cosine"
COLLECTION_NAME = "retail_knowledge_base"
HASH_FILE = ".kb_hash"

SYNONYMS = {
    "replac": "replacement", "defectiv": "defect", "broken": "defect", "faulty": "defect",
    "refunded": "refund", "money back": "refund", "shipping": "delivery",
    "ship": "delivery", "arrive": "delivery", "guarantee": "warranty",
    "send back": "return", "double charg": "duplicate charges",
    "charged twice": "duplicate charges", "wrong item": "incorrect products",
    "wrong product": "incorrect products",
}

STOP = set("""a an the is are was were be can could do does did what which who how when where why
of for to in on at my our your their i we you they it me us if or and not with from by about
after before within any there this that company companys policy policies customer customers
take takes long much many tell please get got have has day days one two three four five six
seven eight nine ten will would should may might offer work works""".split())


def stem(word):
    word = re.sub(r"(ies)$", "y", word)
    word = re.sub(r"(ations?|ments?|ings?|ed|es|s)$", "", word) if len(word) > 4 else word
    return word[:6]


def expand(query):
    q = query.lower()
    extra = [v for k, v in SYNONYMS.items() if k in q]
    return (q + " " + " ".join(extra)).strip()


def chunk_documents(folder=DATA / "Knowledge_Base"):
    """One chunk per blank-line paragraph; the catalog gets one chunk per product."""
    folder = Path(folder)
    if not folder.exists():
        return []
    chunks = []
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = path.stem.replace("_", " ")
        if path.stem == "Product_Catalog":
            parts = []
            for line in text.splitlines():
                m = re.match(r"\s*(\d+)\s+(.+?)\s+(Cooling|Kitchen|Audio|Office)\s+(\d+)\s*$", line)
                if m:
                    parts.append(f"{m[2]} (product {m[1]}, {m[3]} category) price is PKR {int(m[4]):,}.")
                elif "warranty" in line:
                    parts.append(line.strip())
        else:
            parts = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks += [
            {"id": f"{path.name}#{i}", "source": path.name, "title": title, "text": p}
            for i, p in enumerate(parts, 1)
        ]
    return chunks


def _chunks_hash(chunks):
    h = hashlib.sha256(CHUNKER_VERSION.encode("utf-8"))
    for c in chunks:
        h.update(c["id"].encode("utf-8"))
        h.update(c["text"].encode("utf-8"))
    return h.hexdigest()[:16]


class VectorStore:
    """Persistent ChromaDB vector store with cosine distance and lazy rebuild."""

    def __init__(self, db_path=OUT / "chromadb", folder=DATA / "Knowledge_Base",
                 embedding_fn=None, collection_name=COLLECTION_NAME):
        self.db_path = Path(db_path)
        self.folder = Path(folder)
        self.collection_name = collection_name
        self.backend = "tfidf" if (chromadb is None or os.getenv("VECTOR_BACKEND") == "tfidf") else "chromadb"
        self.min_score = 0.12 if self.backend == "tfidf" else 0.45
        self.chunks = []
        self.index = None
        if self.backend == "tfidf":
            self.embedding_fn = embedding_fn
            self.client = None
            self.rebuilt = False
            self.collection = None
            chunks = chunk_documents(self.folder)
            self.chunks = chunks
            self.is_empty = not chunks
            docs = [f"{c['title']}. {c['text']}" for c in chunks]
            self.products = [c["text"].split(" (")[0].lower() for c in chunks
                             if c["source"] == "Product_Catalog.txt" and " (product " in c["text"]]
            self.vocabulary = {stem(w) for d in docs for w in re.findall(r"[a-z]+", d.lower())}
            self.index = TfidfIndex(docs, ngram_range=(1, 2)) if docs else None
            return
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.embedding_fn = embedding_fn or embedding_functions.DefaultEmbeddingFunction()
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.rebuilt = False
        self.is_empty = False
        self.products = []
        self.vocabulary = set()
        self.collection = None
        self._load_or_rebuild()

    def _load_or_rebuild(self):
        chunks = chunk_documents(self.folder)
        if not chunks:
            self.is_empty = True
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            # Ensure stale chunks aren't left around if KB was emptied
            if self.collection.count() > 0:
                existing = self.collection.get()
                if existing.get("ids"):
                    self.collection.delete(ids=existing["ids"])
            return

        docs = [f"{c['title']}. {c['text']}" for c in chunks]
        self.products = [
            c["text"].split(" (")[0].lower()
            for c in chunks
            if c["source"] == "Product_Catalog.txt" and " (product " in c["text"]
        ]
        self.vocabulary = {stem(w) for d in docs for w in re.findall(r"[a-z]+", d.lower())}

        new_hash = _chunks_hash(chunks)
        hash_path = self.db_path / HASH_FILE
        saved_hash = hash_path.read_text(encoding="utf-8").strip() if hash_path.exists() else ""

        try:
            col = self.client.get_collection(
                name=self.collection_name,
                embedding_function=self.embedding_fn,
            )
            if saved_hash == new_hash and col.count() == len(chunks):
                self.collection = col
                self.rebuilt = False
                self.is_empty = False
                return
        except Exception:
            pass

        # Rebuild collection cleanly when documents changed or store is missing/stale
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        col = self.client.create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine", "kb_hash": new_hash},
        )
        col.add(
            ids=[c["id"] for c in chunks],
            documents=docs,
            metadatas=[
                {"source": c["source"], "title": c["title"], "chunk_id": c["id"], "raw_text": c["text"]}
                for c in chunks
            ],
        )
        hash_path.write_text(new_hash, encoding="utf-8")
        self.collection = col
        self.rebuilt = True
        self.is_empty = False

    def count(self):
        if self.backend == "tfidf":
            return len(self.chunks)
        return self.collection.count() if self.collection is not None else 0

    def search(self, query, k=3):
        if self.backend == "tfidf":
            if not self.chunks:
                return []
            sims = self.index.similarities(expand(query))
            order = sorted(range(len(sims)), key=lambda i: -sims[i])[:max(1, int(k))]
            return [{"id": self.chunks[i]["id"], "source": self.chunks[i]["source"],
                     "title": self.chunks[i]["title"], "text": self.chunks[i]["text"],
                     "score": round(sims[i], 4), "distance": round(1 - sims[i], 4)} for i in order]
        if self.collection is None or self.count() == 0:
            return []
        n = min(max(1, int(k)), self.count())
        res = self.collection.query(
            query_texts=[expand(query)],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        hits = []
        for cid, meta, dist, doc in zip(ids, metas, dists, docs):
            meta = meta or {}
            # In cosine space, ChromaDB distance is (1 - cosine_similarity).
            score = max(-1.0, min(1.0, 1.0 - float(dist)))
            text = meta.get("raw_text") or doc
            hits.append({
                "id": meta.get("chunk_id", cid),
                "source": meta.get("source", ""),
                "title": meta.get("title", ""),
                "text": text,
                "score": round(score, 4),
                "distance": round(float(dist), 4),
            })
        return sorted(hits, key=lambda x: -x["score"])

    def get_all(self):
        if self.backend == "tfidf":
            return [{**{f: c[f] for f in ("id", "source", "title", "text")}, "score": 1.0}
                    for c in self.chunks]
        if self.collection is None or self.count() == 0:
            return []
        res = self.collection.get(include=["metadatas", "documents"])
        out = []
        for cid, meta, doc in zip(res.get("ids", []), res.get("metadatas", []), res.get("documents", [])):
            meta = meta or {}
            out.append({
                "id": meta.get("chunk_id", cid),
                "source": meta.get("source", ""),
                "title": meta.get("title", ""),
                "text": meta.get("raw_text") or doc,
                "score": 1.0,
            })
        return out

    def unsupported_terms(self, query):
        """Words in the question that the documents never mention."""
        q = query.lower()
        for phrase, repl in SYNONYMS.items():
            q = re.sub(rf"\b{phrase}\w*", repl, q)
        if any(p in q for p in self.products):
            q = re.sub(r"\bcosts?\b", "price", q)
        words = [w for w in re.findall(r"[a-z]+", q) if len(w) > 2 and w not in STOP]
        return [w for w in words if stem(w) not in self.vocabulary], words


NO_INFO = (
    "I don't have enough information in the company documents to answer that. "
    "Please check with the relevant team."
)
EMPTY_STORE_MSG = (
    "The policy knowledge base is empty, so I cannot answer policy questions right now. "
    "Add .txt documents to data/Knowledge_Base and rerun the pipeline."
)


class KnowledgeAgent:
    name = "Knowledge Agent"
    # Tuned empirically on ChromaDB cosine similarity (all-MiniLM-L6-v2):
    # answerable questions scored 0.506–0.856; irrelevant questions <= 0.445.
    # Paired with term-coverage guard (catches "shipping cost to Karachi" = 0.67).
    MIN_SCORE = 0.45
    MIN_COVERAGE = 0.75

    def __init__(self, store):
        self.store = store

    def run(self, query):
        if self.store is None or self.store.count() == 0:
            return {
                "answer": EMPTY_STORE_MSG,
                "sources": [],
                "citations": [],
                "supported": False,
                "empty_store": True,
            }

        hits = self.store.search(query, k=3)
        unknown, words = self.store.unsupported_terms(query)
        covered = 1 - len(unknown) / max(len(words), 1)
        min_score = getattr(self.store, "min_score", self.MIN_SCORE)
        if not hits or hits[0]["score"] < min_score or covered < self.MIN_COVERAGE:
            return {
                "answer": NO_INFO,
                "sources": [],
                "citations": [],
                "supported": False,
                "empty_store": False,
            }

        used = [
            h for h in hits
            if h["score"] >= max(min_score, hits[0]["score"] * 0.65)
            and h["source"] == hits[0]["source"]
        ][:3]
        if not used:
            used = hits[:1]

        verdict = self._eligibility(query) or self._warranty_length(query)
        if verdict:
            lead, used = verdict
        else:
            lead = "Relevant policy:"
        used = used[:3]
        body = "\n".join(f"- {h['text']} [{h['id']}]" for h in used)
        return {
            "answer": f"{lead}\n{body}",
            "sources": [h["id"] for h in used],
            "citations": used,
            "supported": True,
            "empty_store": False,
        }

    def _warranty_length(self, query):
        """'What is the warranty on X' needs the product's category and the term for it."""
        q = query.lower()
        if not (re.search(r"warranty|guarantee", q) and re.search(r"how long|what|period|month", q)):
            return None
        catalog = [r for r in self.store.get_all() if r["source"] == "Product_Catalog.txt"]
        for r in catalog:
            m = re.match(r"(.+?) \(product \d+, (\w+) category\)", r["text"])
            if m and re.search(rf"\b{re.escape(m[1].lower())}\b", q):
                audio = m[2] == "Audio"
                term = next(
                    (c for c in catalog if c["text"].startswith("Audio products" if audio else "All other")),
                    None,
                )
                if term:
                    months_match = re.search(r"have an? (\w+)-month", term["text"])
                    if months_match:
                        return f"{m[1]} ({m[2]}) has a {months_match[1]}-month warranty.", [r, term]
        return None

    def _eligibility(self, query):
        """Answer 'replace a defective X after N days' using the window written in the policy."""
        q = query.lower()
        numbers = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        }
        m = re.search(r"\b(\d+|" + "|".join(numbers) + r")\s+days?\b", q)
        if not (m and re.search(r"replac", q) and re.search(r"defect|faulty|broken", q)):
            return None
        days = int(numbers.get(m[1], m[1]))
        rows = {
            r["id"]: r for r in self.store.get_all()
            if r["source"] == "Warranty_Policy.txt"
        }
        rule = next((r for r in rows.values() if "replacement" in r["text"]), None)
        window = rule and re.search(r"within (\w+) days", rule["text"])
        if not window:
            return None
        limit = int(numbers.get(window[1], window[1]))
        if days <= limit:
            lead = (
                f"Yes, if a manufacturing defect is confirmed and it was reported within {limit} days "
                f"of delivery (day {days} is inside that window). Accidental damage is excluded."
            )
        else:
            lead = (
                f"Not as a replacement: day {days} is past the {limit}-day window. "
                "An eligible product can be repaired during its warranty period."
            )
        return lead, sorted(rows.values(), key=lambda r: r["id"])
