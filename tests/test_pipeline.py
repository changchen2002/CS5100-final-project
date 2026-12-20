"""
Deterministic, API-free unit tests for src/pipeline.py, using a fake
retriever and a fake LLM, covering the acceptance criteria in
Implementation Specification section 8:

  - Basic RAG never calls the checker; retrieves once; uses the shared generator.
  - RAG with Sufficiency Checking abstains immediately on insufficient evidence
    (no extra retrieval).
  - Gap-Guided Iterative RAG builds a query containing the gap and can recover
    in fewer rounds than Fixed-Query Iterative RAG, which never changes the query.
  - Both iterative configs cap at 2 additional rounds / 6 total distinct chunks,
    and abstain if still insufficient with no new documents available.
  - The last round's addition is always re-checked (no early termination).
  - All four methods get identical initial retrieval results for the same case.
  - Malformed JSON from the checker, after the bounded retry, becomes
    status="error" -- never a false abstain or a false sufficiency judgment.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import run_pipeline
from src.registry import ABSTAIN

DEFAULT_CONFIG = {
    "initial_top_k": 2,
    "additional_top_k": 2,
    "max_additional_rounds": 2,
    "checker_json_retries": 1,
}

MISSING_FACT_MARKER = "MISSING_FACT"


class FakeRetriever:
    """
    Pool of 6 chunks. Base ranking (for any query that does NOT mention the
    gap marker) puts the chunk containing MISSING_FACT last, so Fixed-Query
    Iterative RAG needs the full 2 rounds to reach it. A gap-augmented query
    (one that contains the literal string MISSING_FACT, as Gap-Guided's
    query-rewrite would after being told that's the missing fact) gets a
    different ranking that surfaces it immediately.
    """

    BASE_ORDER = ["c1", "c2", "c3", "c5", "c6", "c4"]
    GAP_ORDER = ["c4", "c3", "c5", "c6", "c1", "c2"]

    POOL = {
        "c1": {"chunk_id": "c1", "document_id": "d1", "title": "T1", "text": "ENTITY_X appears here."},
        "c2": {"chunk_id": "c2", "document_id": "d1", "title": "T1", "text": "ENTITY_Y appears here."},
        "c3": {"chunk_id": "c3", "document_id": "d2", "title": "T2", "text": "irrelevant filler text."},
        "c4": {"chunk_id": "c4", "document_id": "d2", "title": "T2", "text": f"{MISSING_FACT_MARKER} connects X and Y."},
        "c5": {"chunk_id": "c5", "document_id": "d3", "title": "T3", "text": "more filler text."},
        "c6": {"chunk_id": "c6", "document_id": "d3", "title": "T3", "text": "even more filler."},
    }

    def __init__(self, pool_ids=None):
        self.pool_ids = pool_ids or list(self.POOL.keys())
        self.retrieve_call_count = 0

    def retrieve(self, query, corpus_id, top_k, exclude_chunk_ids=None):
        self.retrieve_call_count += 1
        exclude_chunk_ids = exclude_chunk_ids or set()
        order = self.GAP_ORDER if MISSING_FACT_MARKER in query else self.BASE_ORDER
        order = [cid for cid in order if cid in self.pool_ids]
        results = []
        for cid in order:
            if cid in exclude_chunk_ids:
                continue
            if len(results) >= top_k:
                break
            c = dict(self.POOL[cid])
            c["score"] = 1.0
            results.append(c)
        return results


class ScriptedCheckerGeneratorLLM:
    """
    Routes by system prompt content: checker vs generator.
    Checker: sufficient iff MISSING_FACT_MARKER appears in the evidence block.
    Generator: returns a fixed non-ABSTAIN answer (it's only called when the
    checker said sufficient, or for basic_rag which has no checker gate).
    """

    def __init__(self):
        self.calls = []

    def __call__(self, system_prompt, user_prompt):
        self.calls.append((system_prompt[:30], user_prompt))
        if "sufficiency checker" in system_prompt:
            if MISSING_FACT_MARKER in user_prompt:
                return '{"sufficient": true, "missing_information": []}'
            return (
                '{"sufficient": false, "missing_information": '
                f'["{MISSING_FACT_MARKER} connecting ENTITY_X and ENTITY_Y"]}}'
            )
        return "the final answer"


class AlwaysMalformedLLM:
    def __init__(self):
        self.calls = 0

    def __call__(self, system_prompt, user_prompt):
        self.calls += 1
        if "sufficiency checker" in system_prompt:
            return "this is not json at all"
        return "the final answer"


def make_case():
    return {"case_id": "case1", "question": "What connects ENTITY_X and ENTITY_Y?", "corpus_id": "cx"}


def test_basic_rag_never_calls_checker_and_retrieves_once():
    retriever = FakeRetriever()
    llm = ScriptedCheckerGeneratorLLM()
    result = run_pipeline(make_case(), "basic_rag", retriever, llm, DEFAULT_CONFIG)

    assert result["status"] == "completed"
    assert retriever.retrieve_call_count == 1
    assert all("sufficiency checker" not in sp for sp, _ in llm.calls)
    assert result["llm_call_count"] == 1
    assert result["answer"] == "the final answer"
    assert result["abstained"] is False
    assert result["additional_rounds"] == 0


def test_sufficiency_rag_abstains_immediately_without_extra_retrieval():
    retriever = FakeRetriever()
    llm = ScriptedCheckerGeneratorLLM()
    result = run_pipeline(make_case(), "sufficiency_rag", retriever, llm, DEFAULT_CONFIG)

    assert result["status"] == "completed"
    assert result["abstained"] is True
    assert result["answer"] == ABSTAIN
    assert retriever.retrieve_call_count == 1  # only the initial retrieval, no extra rounds
    assert result["additional_rounds"] == 0
    assert result["final_chunk_ids"] == result["initial_chunk_ids"]
    assert len(result["retrieval_trace"]) == 1
    assert result["retrieval_trace"][0]["checker_decision"]["sufficient"] is False


def test_gap_guided_recovers_in_one_round():
    retriever = FakeRetriever()
    llm = ScriptedCheckerGeneratorLLM()
    result = run_pipeline(make_case(), "gap_guided_rag", retriever, llm, DEFAULT_CONFIG)

    assert result["status"] == "completed"
    assert result["abstained"] is False
    assert result["additional_rounds"] == 1
    assert "c4" in result["final_chunk_ids"]
    assert len(set(result["final_chunk_ids"])) <= 6
    # the rewritten query for round 2 must contain the gap text
    assert MISSING_FACT_MARKER in result["retrieval_trace"][1]["query"]


def test_fixed_query_needs_full_two_rounds_and_never_changes_query():
    retriever = FakeRetriever()
    llm = ScriptedCheckerGeneratorLLM()
    result = run_pipeline(make_case(), "fixed_query_rag", retriever, llm, DEFAULT_CONFIG)

    assert result["status"] == "completed"
    assert result["additional_rounds"] == 2  # needs both rounds to reach c4 in base ranking
    assert "c4" in result["final_chunk_ids"]
    assert len(set(result["final_chunk_ids"])) == 6  # c1,c2,c3,c5,c6,c4 -- the full pool, at the cap
    queries_used = [t["query"] for t in result["retrieval_trace"]]
    assert all(q == make_case()["question"] for q in queries_used), "fixed-query must never rewrite the query"
    # last round's addition must be re-checked (not terminated early)
    assert result["retrieval_trace"][-1]["checker_decision"] is not None


def test_iterative_config_abstains_when_no_new_documents_available():
    # Pool restricted to exactly the 2 chunks the initial retrieval already uses.
    retriever = FakeRetriever(pool_ids=["c1", "c2"])
    llm = ScriptedCheckerGeneratorLLM()
    result = run_pipeline(make_case(), "fixed_query_rag", retriever, llm, DEFAULT_CONFIG)

    assert result["status"] == "completed"
    assert result["abstained"] is True
    assert result["additional_rounds"] == 0  # loop broke before any round completed
    assert result["answer"] == ABSTAIN


def test_all_four_methods_share_identical_initial_retrieval():
    case = make_case()
    initials = []
    for method in ["basic_rag", "sufficiency_rag", "gap_guided_rag", "fixed_query_rag"]:
        retriever = FakeRetriever()
        llm = ScriptedCheckerGeneratorLLM()
        result = run_pipeline(case, method, retriever, llm, DEFAULT_CONFIG)
        initials.append(result["initial_chunk_ids"])
    assert all(i == initials[0] for i in initials)


def test_malformed_checker_json_becomes_error_not_abstain_or_success():
    retriever = FakeRetriever()
    llm = AlwaysMalformedLLM()
    result = run_pipeline(make_case(), "sufficiency_rag", retriever, llm, DEFAULT_CONFIG)

    assert result["status"] == "error"
    assert result["error"] is not None
    assert result["abstained"] is None  # never set -- not a real abstain
    assert result["answer"] is None
    # bounded retry: checker_json_retries=1 -> at most 2 checker calls total
    assert llm.calls == 2


def test_max_additional_rounds_and_six_chunk_cap_respected():
    retriever = FakeRetriever()
    llm = ScriptedCheckerGeneratorLLM()
    result = run_pipeline(make_case(), "fixed_query_rag", retriever, llm, DEFAULT_CONFIG)
    assert result["additional_rounds"] <= DEFAULT_CONFIG["max_additional_rounds"]
    total_chunks = DEFAULT_CONFIG["initial_top_k"] + DEFAULT_CONFIG["additional_top_k"] * DEFAULT_CONFIG["max_additional_rounds"]
    assert len(set(result["final_chunk_ids"])) <= total_chunks
