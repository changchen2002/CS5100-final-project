"""
run_pipeline(case, method_config) -> single result (section 4 interface contract).

Implements the retrieval loop behaviour specified in Implementation
Specification 5.1/5.2:
  1. All configs do an initial Top-2 retrieval using the original question.
  2. Basic RAG generates directly (no checker call).
  3. Other configs call the checker; if sufficient, generate.
  4. RAG with Sufficiency Checking abstains immediately if insufficient (no
     extra retrieval).
  5. The two iterative configs continue retrieving (gap-guided query vs.
     fixed original query) up to max_additional_rounds extra rounds of
     additional_top_k new chunks each, re-checking after every addition, and
     never terminating early -- the last addition is always re-checked.
  6. If still insufficient after the round limit (or no new documents are
     available), the case abstains.
  7. Every decision point is appended to retrieval_trace without overwriting
     history, so the full case can be audited after the fact.

One pipeline, one shared LangGraph-equivalent control flow for all four
methods -- there is deliberately no per-method duplicate implementation here.
"""

from __future__ import annotations

import time

from . import prompts
from .checker import check_sufficiency
from .registry import ABSTAIN, METHOD_REGISTRY


def generate_answer(question: str, evidence_chunks: list[dict], llm_call_fn) -> str:
    """Shared generator used identically by all four configs."""
    evidence_block = prompts.format_evidence_block(evidence_chunks)
    user_prompt = prompts.GENERATOR_USER_TEMPLATE.format(question=question, evidence_block=evidence_block)
    return llm_call_fn(prompts.GENERATOR_SYSTEM_PROMPT, user_prompt).strip()


def _dedup_append(existing_ids: list[str], new_chunks: list[dict]) -> list[str]:
    seen = set(existing_ids)
    out = list(existing_ids)
    for c in new_chunks:
        if c["chunk_id"] not in seen:
            out.append(c["chunk_id"])
            seen.add(c["chunk_id"])
    return out


def run_pipeline(
    case: dict,
    method_config_id: str,
    retriever,
    llm_call_fn,
    config: dict,
) -> dict:
    """
    case: {"case_id": str, "question": str, "corpus_id": str | None}
    method_config_id: one of registry.METHOD_ORDER
    retriever: object exposing .retrieve(query, corpus_id, top_k, exclude_chunk_ids) -> list[dict]
    llm_call_fn: (system_prompt, user_prompt) -> str  (raises on hard API failure)
    config: parsed experiment.yaml dict (uses initial_top_k, additional_top_k,
            max_additional_rounds, checker_json_retries)

    Returns a dict matching the section 7.1 result schema exactly.
    """
    method = METHOD_REGISTRY[method_config_id]
    case_id = case["case_id"]
    question = case["question"]
    corpus_id = case.get("corpus_id")

    initial_top_k = config["initial_top_k"]
    additional_top_k = config["additional_top_k"]
    max_rounds = config["max_additional_rounds"]
    checker_retries = config.get("checker_json_retries", 1)

    result = {
        "case_id": case_id,
        "method": method_config_id,
        "scene": None,  # filled in offline by evaluate.py
        "status": "completed",
        "initial_chunk_ids": [],
        "retrieval_trace": [],
        "final_chunk_ids": [],
        "additional_rounds": 0,
        "llm_call_count": 0,
        "answer": None,
        "abstained": None,
        "latency_s": None,
        "error": None,
    }

    t0 = time.time()
    try:
        # Step 1: initial Top-2 retrieval with the original query, for every config.
        initial_chunks = retriever.retrieve(question, corpus_id, initial_top_k, exclude_chunk_ids=set())
        current_chunk_ids = [c["chunk_id"] for c in initial_chunks]
        result["initial_chunk_ids"] = list(current_chunk_ids)
        chunk_lookup = {c["chunk_id"]: c for c in initial_chunks}

        def chunks_for(ids):
            return [chunk_lookup[i] for i in ids]

        # Step 2: Basic RAG never calls the checker.
        if not method.use_sufficiency_check:
            answer = generate_answer(question, chunks_for(current_chunk_ids), llm_call_fn)
            result["llm_call_count"] += 1
            result["final_chunk_ids"] = current_chunk_ids
            result["answer"] = answer
            result["abstained"] = answer.strip() == ABSTAIN
            result["latency_s"] = time.time() - t0
            return result

        # Step 3: checker on the initial evidence.
        decision = check_sufficiency(
            question, chunks_for(current_chunk_ids), llm_call_fn, max_retries=checker_retries
        )
        result["llm_call_count"] += decision["llm_call_count"]
        if decision["status"] == "error":
            result["status"] = "error"
            result["error"] = decision["error"]
            result["final_chunk_ids"] = current_chunk_ids
            result["retrieval_trace"].append(
                {"query": question, "retrieved_chunk_ids": list(current_chunk_ids), "checker_decision": None}
            )
            result["latency_s"] = time.time() - t0
            return result

        result["retrieval_trace"].append(
            {
                "query": question,
                "retrieved_chunk_ids": list(current_chunk_ids),
                "checker_decision": {
                    "sufficient": decision["sufficient"],
                    "missing_information": decision["missing_information"],
                },
            }
        )

        if decision["sufficient"]:
            answer = generate_answer(question, chunks_for(current_chunk_ids), llm_call_fn)
            result["llm_call_count"] += 1
            result["final_chunk_ids"] = current_chunk_ids
            result["answer"] = answer
            result["abstained"] = answer.strip() == ABSTAIN
            result["latency_s"] = time.time() - t0
            return result

        # Insufficient after the initial retrieval.
        if not method.iterative_retrieval:
            # RAG with Sufficiency Checking: abstain immediately, no extra retrieval.
            result["final_chunk_ids"] = current_chunk_ids
            result["answer"] = ABSTAIN
            result["abstained"] = True
            result["latency_s"] = time.time() - t0
            return result

        # Step 4/5: iterative retrieval (Gap-Guided or Fixed-Query).
        missing_info = decision["missing_information"]
        rounds_done = 0
        while rounds_done < max_rounds:
            if method.query_strategy == "gap_guided":
                # Directly concatenate the structured gap into the query; no extra LLM call.
                next_query = question + " " + " ".join(missing_info)
            else:
                next_query = question  # Fixed-Query Iterative RAG never changes the query.

            new_chunks = retriever.retrieve(
                next_query, corpus_id, additional_top_k, exclude_chunk_ids=set(current_chunk_ids)
            )
            if not new_chunks:
                # No more documents to add -- stop without a redundant re-check.
                break

            current_chunk_ids = _dedup_append(current_chunk_ids, new_chunks)
            chunk_lookup.update({c["chunk_id"]: c for c in new_chunks})
            rounds_done += 1

            decision = check_sufficiency(
                question, chunks_for(current_chunk_ids), llm_call_fn, max_retries=checker_retries
            )
            result["llm_call_count"] += decision["llm_call_count"]
            if decision["status"] == "error":
                result["status"] = "error"
                result["error"] = decision["error"]
                result["final_chunk_ids"] = current_chunk_ids
                result["additional_rounds"] = rounds_done
                result["retrieval_trace"].append(
                    {
                        "query": next_query,
                        "retrieved_chunk_ids": [c["chunk_id"] for c in new_chunks],
                        "checker_decision": None,
                    }
                )
                result["latency_s"] = time.time() - t0
                return result

            result["retrieval_trace"].append(
                {
                    "query": next_query,
                    "retrieved_chunk_ids": [c["chunk_id"] for c in new_chunks],
                    "checker_decision": {
                        "sufficient": decision["sufficient"],
                        "missing_information": decision["missing_information"],
                    },
                }
            )

            if decision["sufficient"]:
                answer = generate_answer(question, chunks_for(current_chunk_ids), llm_call_fn)
                result["llm_call_count"] += 1
                result["final_chunk_ids"] = current_chunk_ids
                result["additional_rounds"] = rounds_done
                result["answer"] = answer
                result["abstained"] = answer.strip() == ABSTAIN
                result["latency_s"] = time.time() - t0
                return result

            missing_info = decision["missing_information"]
            # loop continues if rounds_done < max_rounds

        # Exhausted rounds (or ran out of documents) and still insufficient.
        result["final_chunk_ids"] = current_chunk_ids
        result["additional_rounds"] = rounds_done
        result["answer"] = ABSTAIN
        result["abstained"] = True
        result["latency_s"] = time.time() - t0
        return result

    except Exception as e:  # noqa: BLE001 -- deliberately broad: any failure is a visible execution error
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        result["latency_s"] = time.time() - t0
        return result
