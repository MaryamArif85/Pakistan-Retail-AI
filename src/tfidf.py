"""Pure-Python TF-IDF cosine (sklearn-compatible maths), fallback for slim deploys."""
import math
import re
from collections import Counter

def _terms(text, analyzer, ngram_range):
    text = str(text).lower()
    if analyzer == "char_wb":
        terms = []
        for word in re.findall(r"\S+", text):
            padded = f" {word} "
            for n in range(ngram_range[0], ngram_range[1] + 1):
                terms += [padded[i:i + n] for i in range(len(padded) - n + 1)]
        return terms
    words = re.findall(r"[a-z0-9]+", text)
    terms = []
    for n in range(ngram_range[0], ngram_range[1] + 1):
        terms += [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return terms

class TfidfIndex:
    def __init__(self, docs, analyzer="word", ngram_range=(1, 1)):
        self.analyzer, self.ngram_range = analyzer, ngram_range
        counts = [Counter(_terms(d, analyzer, ngram_range)) for d in docs]
        df = Counter()
        for c in counts:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.vectors = [self._vec(c) for c in counts]

    def _vec(self, counts):
        v = {t: c * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def similarities(self, query):
        q = self._vec(Counter(_terms(query, self.analyzer, self.ngram_range)))
        return [sum(q.get(t, 0.0) * w for t, w in v.items()) for v in self.vectors]
