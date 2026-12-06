"""BM25 lexical tier tests (the no-model search fallback)."""
from __future__ import annotations

import json

from app.storage.bm25_search import BM25Index, stem
from app.storage.browser import bm25_search, search_sessions
from app.storage.semantic_search import (
    ModelNotAvailableError,
    SemanticSearchIndex,
)
from app.storage.sessions import create_session
from app.transcription.names_dictionary import NamesDictionary


def _session(root, name, text):
    target = create_session(root, app_name="Teams")
    (target / "transcript.txt").write_text(text, encoding="utf-8")
    (target / "transcript.json").write_text(json.dumps(
        {"model": "tiny", "segments": [
            {"start": 0.0, "end": 5.0, "text": text,
             "speaker": "SPEAKER_00"}]}), encoding="utf-8")
    return target


def test_bm25_ranking_term_frequency_and_length():
    index = BM25Index([
        ("dense", "budget budget budget deadline"),
        ("sparse", "budget " + "filler " * 40),
        ("none", "lunch plans tomorrow"),
    ])
    hits = index.search("budget")
    assert [h.doc_id for h in hits] == ["dense", "sparse"]
    assert hits[0].score > hits[1].score > 0


def test_stemming_collides_inflections():
    assert stem("decisions") == stem("decided") == stem("decision")
    assert stem("meetings") == stem("meeting")
    index = BM25Index([("a", "we decided the budget yesterday"),
                       ("b", "lunch tomorrow")])
    assert [h.doc_id for h in index.search("decisions")] == ["a"]


def test_phrase_match_outranks_scattered_terms():
    index = BM25Index([
        ("phrase", "the project budget was approved today"),
        ("scattered", "project plans and later a budget review"),
    ])
    hits = index.search('"project budget"')
    assert hits[0].doc_id == "phrase"
    assert hits[0].score > hits[1].score


def test_fuzzy_alias_matches_mistranscription_of_dictionary_term():
    index = BM25Index(
        [("a", "she ordered a capuchin at the cafe"),
         ("b", "the quarterly budget review")],
        alias_terms=["cappuccino"])
    assert [h.doc_id for h in index.search("cappuccino")] == ["a"]
    # Without the dictionary seed there is no fuzzy expansion.
    plain = BM25Index([("a", "she ordered a capuchin at the cafe")])
    assert plain.search("cappuccino") == []


def test_correction_alias_matches_both_directions():
    index = BM25Index(
        [("a", "the meat trace recording finished")],
        alias_terms=["MeetTrace"],
        aliases={"Meat Trace": ["MeetTrace"],
                 "MeetTrace": ["Meat Trace"]})
    assert [h.doc_id for h in index.search("MeetTrace")] == ["a"]


class BrokenEmbedder:
    def embed(self, texts):
        raise ModelNotAvailableError("model not downloaded (test)")

    def embed_one(self, text):
        raise ModelNotAvailableError("model not downloaded (test)")


def test_fallback_when_model_absent(tmp_path):
    budget = _session(tmp_path, "budget",
                      "we decided the project budget and deadline")
    _session(tmp_path, "lunch", "lunch plans tomorrow")
    index = SemanticSearchIndex(tmp_path, embedder=BrokenEmbedder())
    hits = search_sessions(tmp_path, "decisions", mode="hybrid",
                           index=index)
    assert [s.session_id for s in hits] == [budget.name]


def test_bm25_search_hits_carry_match_type_and_score(tmp_path):
    cafe = _session(tmp_path, "cafe",
                    "she ordered a capuchin at the cafe")
    dictionary = NamesDictionary(names=["cappuccino"], corrections={})
    hits = bm25_search(tmp_path, "cappuccino", dictionary=dictionary)
    assert [(h.session_id, h.match_type) for h in hits] == [
        (cafe.name, "bm25")]
    assert hits[0].score > 0
    assert "capuchin" in hits[0].snippet


def test_bm25_fallback_keeps_substring_recall(tmp_path):
    budget = _session(tmp_path, "budget", "the budget review")
    hits = bm25_search(tmp_path, "budg",
                       dictionary=NamesDictionary())
    assert [(h.session_id, h.match_type) for h in hits] == [
        (budget.name, "text")]
