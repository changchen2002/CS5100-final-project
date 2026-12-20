import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import determine_scene, evaluate, exact_match, f1_score, normalize_answer
from src.registry import (
    ABSTAIN,
    SCENE_INITIALLY_SUFFICIENT,
    SCENE_RECOVERABLE_INSUFFICIENCY,
    SCENE_UNANSWERABLE_IN_CORPUS,
    SCENE_UNKNOWN,
)


def test_normalize_answer_basics():
    assert normalize_answer("The Quick, Brown Fox!") == "quick brown fox"
    assert normalize_answer(None) == ""
    assert normalize_answer("Yes, it is.") == "yes"
    assert normalize_answer("No.") == "no"


def test_exact_match_and_f1():
    assert exact_match("Paris", "paris") is True
    assert exact_match("the Eiffel Tower", "Eiffel Tower") is True
    assert f1_score("red blue green", "red blue yellow") == 2 / 3
    assert f1_score("", "something") == 0.0


def test_determine_scene_initially_sufficient():
    meta = {
        "answerable_in_corpus": True,
        "gold_evidence": [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
    }
    assert determine_scene(meta, ["c1", "c2", "c3"]) == SCENE_INITIALLY_SUFFICIENT


def test_determine_scene_recoverable():
    meta = {
        "answerable_in_corpus": True,
        "gold_evidence": [{"chunk_id": "c1"}, {"chunk_id": "c9"}],
    }
    assert determine_scene(meta, ["c1", "c2"]) == SCENE_RECOVERABLE_INSUFFICIENCY


def test_determine_scene_unanswerable():
    meta = {"answerable_in_corpus": False, "gold_evidence": []}
    assert determine_scene(meta, ["c1", "c2"]) == SCENE_UNANSWERABLE_IN_CORPUS


def test_determine_scene_unknown_when_evidence_unmapped():
    meta = {
        "answerable_in_corpus": True,
        "gold_evidence": [{"chunk_id": "unknown"}],
    }
    assert determine_scene(meta, ["c1", "c2"]) == SCENE_UNKNOWN


def _completed(case_id, method, answer, abstained, initial_chunk_ids, final_chunk_ids=None, trace=None):
    return {
        "case_id": case_id,
        "method": method,
        "scene": None,
        "status": "completed",
        "initial_chunk_ids": initial_chunk_ids,
        "retrieval_trace": trace or [],
        "final_chunk_ids": final_chunk_ids or initial_chunk_ids,
        "additional_rounds": 0,
        "llm_call_count": 1,
        "answer": answer,
        "abstained": abstained,
        "latency_s": 1.0,
        "error": None,
    }


def test_evaluate_em_f1_coverage_and_abstention():
    metadata = {
        "q1": {
            "case_id": "q1",
            "question_id": "q1",
            "gold_answer": "Paris",
            "gold_evidence": [{"chunk_id": "c1"}],
            "answerable_in_corpus": True,
            "question_type": "inference_query",
        },
        "q2": {
            "case_id": "q2",
            "question_id": "q2",
            "gold_answer": None,
            "gold_evidence": [],
            "answerable_in_corpus": False,
            "question_type": "null_query",
        },
    }
    results = [
        _completed("q1", "basic_rag", "paris", False, ["c1"]),
        _completed("q2", "basic_rag", ABSTAIN, True, ["c5"]),
    ]
    out = evaluate(results, metadata)
    summary = out["summary"]["basic_rag"]

    assert summary["answer_em"] == 1.0
    assert summary["answer_f1"] == 1.0
    assert summary["coverage_answerable"] == 1.0
    assert summary["coverage_unanswerable"] == 0.0  # it abstained, so it didn't "answer" the unanswerable one
    assert summary["correct_abstention_rate"] == 1.0  # correctly abstained on the unanswerable case


def test_evaluate_null_denominator_when_no_unanswerable_cases():
    metadata = {
        "q1": {
            "case_id": "q1",
            "question_id": "q1",
            "gold_answer": "Paris",
            "gold_evidence": [{"chunk_id": "c1"}],
            "answerable_in_corpus": True,
            "question_type": "inference_query",
        },
    }
    results = [_completed("q1", "basic_rag", "paris", False, ["c1"])]
    out = evaluate(results, metadata)
    summary = out["summary"]["basic_rag"]
    # no unanswerable cases at all -> correct_abstention_rate must be null, never fabricated as 0% or 100%
    assert summary["correct_abstention_rate"] is None


def test_evaluate_evidence_recovery_rate():
    metadata = {
        "q1": {
            "case_id": "q1",
            "question_id": "q1",
            "gold_answer": "X",
            "gold_evidence": [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
            "answerable_in_corpus": True,
            "question_type": "inference_query",
        },
    }
    # initial retrieval only has c3 (so scene = recoverable_insufficiency),
    # but final_chunk_ids recovers both c1 and c2.
    results = [_completed("q1", "gap_guided_rag", "x", False, ["c3"], final_chunk_ids=["c3", "c1", "c2"])]
    out = evaluate(results, metadata)
    summary = out["summary"]["gap_guided_rag"]
    assert summary["evidence_recovery_rate"] == 1.0


def test_evaluate_handles_error_records_without_crashing():
    metadata = {
        "q1": {
            "case_id": "q1",
            "question_id": "q1",
            "gold_answer": "X",
            "gold_evidence": [],
            "answerable_in_corpus": True,
            "question_type": "inference_query",
        },
    }
    results = [
        {
            "case_id": "q1",
            "method": "basic_rag",
            "scene": None,
            "status": "error",
            "initial_chunk_ids": [],
            "retrieval_trace": [],
            "final_chunk_ids": [],
            "additional_rounds": 0,
            "llm_call_count": 1,
            "answer": None,
            "abstained": None,
            "latency_s": None,
            "error": "boom",
        }
    ]
    out = evaluate(results, metadata)
    summary = out["summary"]["basic_rag"]
    assert summary["n_error"] == 1
    assert summary["n_completed"] == 0
