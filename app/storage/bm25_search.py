"""BM25 lexical search tier — the no-model fallback for search.

Pure Python, stdlib only, no download and no persisted index:
the corpus is built in memory from transcript text the caller
already reads, so there is nothing to migrate or delete. This
tier runs only when the MiniLM embedding model is unavailable
(see :mod:`app.storage.browser`); when the model is present the
hybrid ranking is untouched.

Scoring is classic BM25 (k1=1.2, b=0.75) over lightly stemmed
tokens, with two additions:

- **Phrase matching** — a quoted phrase (or a multi-word query
  whose stemmed tokens occur contiguously) earns a boost, so
  exact-phrase documents outrank scattered-term ones.
- **Sounds-like aliases** — query terms that appear in the
  user's names dictionary (names plus mishearing corrections,
  see :mod:`app.transcription.names_dictionary`) also match
  near-miss spellings in the transcript at reduced weight, so a
  mis-transcription of a known term ("capuchin" for a dictionary
  term "cappuccino") still finds the session. Explicit
  correction pairs alias in both directions at higher weight.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

BM25_K1 = 1.2
BM25_B = 0.75

#: Weight of an explicit names-dictionary correction alias
#: relative to an exact term match.
_ALIAS_WEIGHT = 0.8
#: Weight of a fuzzy (edit-distance) alias match.
_FUZZY_WEIGHT = 0.5
#: Minimum edit similarity (1 - distance / longer length) for a
#: fuzzy alias; same first letter is also required.
_FUZZY_MIN_SIMILARITY = 0.55

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PHRASE_RE = re.compile(r'"([^"]+)"')


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, accents stripped."""
    folded = unicodedata.normalize("NFKD", text or "")
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return _TOKEN_RE.findall(folded.lower())


def stem(token: str) -> str:
    """Light English stemmer: enough that inflections collide.

    "decisions" / "decided" / "decision" all stem to "decid";
    "meetings" / "meeting" to "meet". Deliberately conservative
    for short tokens so names are not mangled.
    """
    word = token
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("es") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if word.endswith("ing") and len(word) > 5:
        word = _undouble(word[:-3])
    elif word.endswith("ed") and len(word) > 4:
        word = _undouble(word[:-2])
    if word.endswith("ision") and len(word) > 6:
        word = word[:-5] + "id"
    elif word.endswith("ation") and len(word) > 7:
        word = word[:-5] + "at"
    elif word.endswith("ly") and len(word) > 5:
        word = word[:-2]
    return word


def _undouble(word: str) -> str:
    if len(word) >= 2 and word[-1] == word[-2] and word[-1] not in "aeiou":
        return word[:-1]
    return word


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 4:
        return abs(len(a) - len(b))
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


@dataclass
class BM25Hit:
    """One ranked document hit from the lexical tier."""

    doc_id: str
    score: float
    matched_terms: list[str] = field(default_factory=list)


class BM25Index:
    """In-memory BM25 over ``(doc_id, text)`` pairs.

    ``alias_terms`` are vocabulary terms (from the names
    dictionary) eligible for fuzzy matching; ``aliases`` maps a
    term to explicit alternate spellings (correction pairs,
    both directions). Both are optional.
    """

    def __init__(self, documents: list[tuple[str, str]],
                 alias_terms: list[str] | None = None,
                 aliases: dict[str, list[str]] | None = None) -> None:
        self._doc_ids: list[str] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_counts: list[Counter] = []
        doc_freq: Counter = Counter()
        for doc_id, text in documents:
            tokens = [stem(t) for t in tokenize(text)]
            self._doc_ids.append(doc_id)
            self._doc_tokens.append(tokens)
            counts = Counter(tokens)
            self._doc_counts.append(counts)
            doc_freq.update(counts.keys())
        self._doc_freq = doc_freq
        self._avg_len = (sum(len(t) for t in self._doc_tokens)
                         / len(self._doc_tokens)) if self._doc_tokens else 0.0
        self._vocabulary = set(doc_freq)
        self._alias_terms = {stem(t) for term in (alias_terms or [])
                             for t in tokenize(term)}
        self._aliases: dict[str, set[str]] = {}
        for term, alternates in (aliases or {}).items():
            for token in tokenize(term):
                bucket = self._aliases.setdefault(stem(token), set())
                for alternate in alternates:
                    bucket.update(stem(t) for t in tokenize(alternate))

    def _idf(self, term: str) -> float:
        n_docs = len(self._doc_ids)
        df = self._doc_freq.get(term, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _expansions(self, term: str) -> list[tuple[str, float]]:
        """(index term, weight) pairs a query term matches."""
        out: dict[str, float] = {term: 1.0}
        for alternate in self._aliases.get(term, ()):  # explicit pairs
            out[alternate] = max(out.get(alternate, 0.0), _ALIAS_WEIGHT)
        if term in self._alias_terms and len(term) >= 4:
            for candidate in self._vocabulary:
                if candidate == term or candidate[0] != term[0]:
                    continue
                if abs(len(candidate) - len(term)) > 4:
                    continue
                similarity = 1.0 - _edit_distance(term, candidate) / max(
                    len(term), len(candidate))
                if similarity >= _FUZZY_MIN_SIMILARITY:
                    out[candidate] = max(out.get(candidate, 0.0),
                                         _FUZZY_WEIGHT)
        return sorted(out.items())

    def search(self, query: str, top_k: int = 10) -> list[BM25Hit]:
        """Ranked hits for ``query`` (best first, score > 0)."""
        raw_phrases = [[stem(t) for t in tokenize(p)]
                       for p in _PHRASE_RE.findall(query or "")]
        phrases = [p for p in raw_phrases if len(p) >= 2]
        query_terms = [stem(t) for t in tokenize(
            _PHRASE_RE.sub(" ", query or ""))]
        for phrase in raw_phrases:
            query_terms.extend(phrase)
        query_terms = list(dict.fromkeys(query_terms))
        if not query_terms or not self._doc_ids:
            return []
        if not phrases and len(query_terms) >= 2:
            phrases = [query_terms]
        expansions = {term: self._expansions(term)
                      for term in query_terms}
        hits: list[BM25Hit] = []
        for idx, counts in enumerate(self._doc_counts):
            doc_len = len(self._doc_tokens[idx]) or 1
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len
                              / (self._avg_len or 1.0))
            score = 0.0
            matched: list[str] = []
            for term in query_terms:
                best = 0.0
                for candidate, weight in expansions[term]:
                    tf = counts.get(candidate, 0)
                    if not tf:
                        continue
                    value = weight * self._idf(candidate) * (
                        tf * (BM25_K1 + 1.0) / (tf + norm))
                    best = max(best, value)
                if best:
                    score += best
                    matched.append(term)
            if not score:
                continue
            tokens = self._doc_tokens[idx]
            for phrase in phrases:
                if _contains_phrase(tokens, phrase):
                    score += sum(self._idf(t) for t in phrase)
            hits.append(BM25Hit(doc_id=self._doc_ids[idx], score=score,
                                matched_terms=matched))
        hits.sort(key=lambda h: -h.score)
        return hits[:top_k] if top_k and top_k > 0 else hits


def _contains_phrase(tokens: list[str], phrase: list[str]) -> bool:
    if not phrase:
        return False
    width = len(phrase)
    first = phrase[0]
    limit = len(tokens) - width + 1
    for i in range(limit):
        if tokens[i] == first and tokens[i:i + width] == phrase:
            return True
    return False


__all__ = ["BM25_B", "BM25_K1", "BM25Hit", "BM25Index", "stem", "tokenize"]
