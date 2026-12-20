"""
evaluate.py --results results/<RUN_ID>/predictions.jsonl --metadata_dir data/ --out_dir results/<RUN_ID>/

evaluate(results, evaluation_metadata) -> per_case metrics + summary
(Implementation Specification section 6, offline / post-hoc computation.)

IMPORTANT: the answer normalization rules below (normalize_answer) are a
baseline (lowercasing, punctuation/article stripping, whitespace collapse,
plus basic yes/no normalization). Implementation Spec 6 requires the team to
FIX this before the official run -- review it against a few sample questions
first; do not change it after looking at official results.

unsupported_answer_rate requires an independent human or separate-judge
verification pass that this script cannot perform on its own; it is always
reported as null here, with the sample size left for the team to fill in
after manual review (never filled in from the same model that produced the
answers -- spec section 6 forbids using the checker/generator as its own
ground truth).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import string
from collections import Counter, defaultdict

from src.registry import (
    ABSTAIN,
    METHOD_ORDER,
    SCENE_INITIALLY_SUFFICIENT,
    SCENE_RECOVERABLE_INSUFFICIENCY,
    SCENE_UNANSWERABLE_IN_CORPUS,
    SCENE_UNKNOWN,
    report_name_for,
)


# ---------- answer normalization (baseline; fix/extend before formal run) ----------

_ARTICLES = {"a", "an", "the"}
_YES_WORDS = {"yes", "true", "correct"}
_NO_WORDS = {"no", "false", "incorrect"}


def normalize_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    tokens = [t for t in s.split() if t not in _ARTICLES]
    if tokens and tokens[0] in _YES_WORDS:
        return "yes"
    if tokens and tokens[0] in _NO_WORDS:
        return "no"
    return " ".join(tokens)


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


# ---------- scene labeling ----------


def determine_scene(meta: dict, initial_chunk_ids: list[str]) -> str:
    if not meta["answerable_in_corpus"]:
        return SCENE_UNANSWERABLE_IN_CORPUS
    gold_chunk_ids = {ev["chunk_id"] for ev in meta.get("gold_evidence", [])}
    if not gold_chunk_ids or "unknown" in gold_chunk_ids:
        return SCENE_UNKNOWN
    if gold_chunk_ids.issubset(set(initial_chunk_ids)):
        return SCENE_INITIALLY_SUFFICIENT
    return SCENE_RECOVERABLE_INSUFFICIENCY


# ---------- core evaluation ----------


def evaluate(results: list[dict], evaluation_metadata: dict[str, dict]) -> dict:
    """
    results: list of prediction records (section 7.1 schema), possibly
             spanning multiple methods.
    evaluation_metadata: case_id -> metadata dict (section 3.1 schema)

    Returns {"per_case": [...], "summary": {method_id: {...metrics...}}}
    """
    by_method = defaultdict(list)
    for r in results:
        by_method[r["method"]].append(r)

    per_case_out = []
    summary = {}

    for method in METHOD_ORDER:
        records = by_method.get(method, [])
        if not records:
            continue

        completed = [r for r in records if r["status"] == "completed"]
        errored = [r for r in records if r["status"] == "error"]

        scenes_for_case = {}
        for r in completed:
            meta = evaluation_metadata.get(r["case_id"])
            if meta is None:
                continue
            scene = determine_scene(meta, r["initial_chunk_ids"])
            scenes_for_case[r["case_id"]] = scene
            per_case_out.append(
                {
                    "case_id": r["case_id"],
                    "method": method,
                    "scene": scene,
                    "status": r["status"],
                    "abstained": r["abstained"],
                    "answer": r["answer"],
                    "gold_answer": meta.get("gold_answer"),
                    "em": exact_match(r["answer"], meta.get("gold_answer", ""))
                    if meta["answerable_in_corpus"] and not r["abstained"]
                    else False,
                    "f1": f1_score(r["answer"], meta.get("gold_answer", ""))
                    if meta["answerable_in_corpus"] and not r["abstained"]
                    else 0.0,
                }
            )
        for r in errored:
            per_case_out.append(
                {
                    "case_id": r["case_id"],
                    "method": method,
                    "scene": None,
                    "status": "error",
                    "abstained": None,
                    "answer": None,
                    "gold_answer": evaluation_metadata.get(r["case_id"], {}).get("gold_answer"),
                    "em": False,
                    "f1": 0.0,
                }
            )

        # --- metrics ---
        answerable_cases = [
            r for r in completed if evaluation_metadata.get(r["case_id"], {}).get("answerable_in_corpus")
        ]
        unanswerable_cases = [
            r
            for r in completed
            if evaluation_metadata.get(r["case_id"], {}).get("answerable_in_corpus") is False
        ]
        # errored cases also count against coverage/correctness denominators:
        all_answerable_ids = {
            cid for cid, m in evaluation_metadata.items() if m.get("answerable_in_corpus")
        }
        all_unanswerable_ids = {
            cid for cid, m in evaluation_metadata.items() if m.get("answerable_in_corpus") is False
        }
        case_ids_this_method = {r["case_id"] for r in records}
        relevant_answerable = all_answerable_ids & case_ids_this_method
        relevant_unanswerable = all_unanswerable_ids & case_ids_this_method

        def em_f1_for(case_id):
            r = next((x for x in completed if x["case_id"] == case_id), None)
            meta = evaluation_metadata[case_id]
            if r is None or r["abstained"] or r["status"] != "completed":
                return 0.0, 0.0
            return (
                1.0 if exact_match(r["answer"], meta["gold_answer"]) else 0.0,
                f1_score(r["answer"], meta["gold_answer"]),
            )

        em_vals, f1_vals = [], []
        for cid in relevant_answerable:
            em, f1 = em_f1_for(cid)
            em_vals.append(em)
            f1_vals.append(f1)
        answer_em = sum(em_vals) / len(em_vals) if em_vals else None
        answer_f1 = sum(f1_vals) / len(f1_vals) if f1_vals else None

        answered_records = [r for r in completed if not r["abstained"]]
        answered_answerable = [r for r in answered_records if r["case_id"] in relevant_answerable]
        correct_answered = sum(
            1 for r in answered_answerable if exact_match(r["answer"], evaluation_metadata[r["case_id"]]["gold_answer"])
        )
        selective_accuracy = (
            correct_answered / len(answered_answerable) if answered_answerable else None
        )

        total_cases = len(case_ids_this_method)
        coverage_overall = len(answered_records) / total_cases if total_cases else None
        coverage_answerable = (
            len([r for r in answered_records if r["case_id"] in relevant_answerable]) / len(relevant_answerable)
            if relevant_answerable
            else None
        )
        coverage_unanswerable = (
            len([r for r in answered_records if r["case_id"] in relevant_unanswerable]) / len(relevant_unanswerable)
            if relevant_unanswerable
            else None
        )

        correct_abstentions = sum(
            1
            for r in completed
            if r["case_id"] in relevant_unanswerable and r["abstained"]
        )
        correct_abstention_rate = (
            correct_abstentions / len(relevant_unanswerable) if relevant_unanswerable else None
        )

        # Evidence Recovery Rate: among recoverable_insufficiency cases, did
        # final_chunk_ids end up covering ALL gold evidence chunk_ids?
        recoverable_cases = [r for r in completed if scenes_for_case.get(r["case_id"]) == SCENE_RECOVERABLE_INSUFFICIENCY]
        if recoverable_cases:
            recovered = 0
            for r in recoverable_cases:
                gold_ids = {ev["chunk_id"] for ev in evaluation_metadata[r["case_id"]]["gold_evidence"]}
                if gold_ids.issubset(set(r["final_chunk_ids"])):
                    recovered += 1
            evidence_recovery_rate = recovered / len(recoverable_cases)
        else:
            evidence_recovery_rate = None

        # Sufficiency checking confusion matrix (only over reliably-labeled,
        # i.e. non-"unknown"-scene cases, and only for completed checker calls).
        tp = fp = fn = tn = 0
        reliable_labeled_checks = 0
        for r in completed:
            scene = scenes_for_case.get(r["case_id"])
            if scene == SCENE_UNKNOWN or scene is None:
                continue
            meta = evaluation_metadata[r["case_id"]]
            gold_ids = {ev["chunk_id"] for ev in meta.get("gold_evidence", [])}
            for trace in r["retrieval_trace"]:
                decision = trace["checker_decision"]
                if decision is None:
                    continue
                reliable_labeled_checks += 1
                evidence_so_far = set(trace["retrieved_chunk_ids"])
                # accumulate: retrieval_trace entries are sequential; use
                # running union up to and including this entry
                actually_sufficient = meta["answerable_in_corpus"] and gold_ids and gold_ids.issubset(
                    _running_union(r["retrieval_trace"], trace)
                )
                predicted_sufficient = decision["sufficient"]
                if predicted_sufficient and actually_sufficient:
                    tp += 1
                elif predicted_sufficient and not actually_sufficient:
                    fp += 1
                elif not predicted_sufficient and actually_sufficient:
                    fn += 1
                else:
                    tn += 1
        sufficiency_total = tp + fp + fn + tn
        sufficiency_accuracy = (tp + tn) / sufficiency_total if sufficiency_total else None

        latencies = [r["latency_s"] for r in completed if r["latency_s"] is not None]
        mean_latency_s = sum(latencies) / len(latencies) if latencies else None

        summary[method] = {
            "report_name": report_name_for(method),
            "n_total": total_cases,
            "n_completed": len(completed),
            "n_error": len(errored),
            "answer_em": answer_em,
            "answer_f1": answer_f1,
            "selective_accuracy": selective_accuracy,
            "coverage_overall": coverage_overall,
            "coverage_answerable": coverage_answerable,
            "coverage_unanswerable": coverage_unanswerable,
            "correct_abstention_rate": correct_abstention_rate,
            "evidence_recovery_rate": evidence_recovery_rate,
            "sufficiency_accuracy": sufficiency_accuracy,
            "sufficiency_confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "unsupported_answer_rate": None,  # requires independent manual/judge verification
            "mean_latency_s": mean_latency_s,
        }

    return {"per_case": per_case_out, "summary": summary}


def _running_union(trace_list, up_to_entry):
    union = set()
    for t in trace_list:
        union |= set(t["retrieved_chunk_ids"])
        if t is up_to_entry:
            break
    return union


# ---------- CLI ----------


def load_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="path to predictions.jsonl")
    ap.add_argument("--metadata_dir", default="data")
    ap.add_argument("--out_dir", default=None, help="defaults to the results file's directory")
    args = ap.parse_args()

    results = load_jsonl(args.results)
    metadata = {}
    for name in ["eval_metadata_debug.jsonl", "eval_metadata_test.jsonl"]:
        path = os.path.join(args.metadata_dir, name)
        if os.path.exists(path):
            for m in load_jsonl(path):
                metadata[m["case_id"]] = m

    out = evaluate(results, metadata)
    out_dir = args.out_dir or os.path.dirname(args.results)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        if out["per_case"]:
            writer = csv.DictWriter(f, fieldnames=list(out["per_case"][0].keys()))
            writer.writeheader()
            writer.writerows(out["per_case"])

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        if out["summary"]:
            fieldnames = ["method"] + list(next(iter(out["summary"].values())).keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for method, row in out["summary"].items():
                writer.writerow({"method": method, **row})

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(out["summary"], f, indent=2)

    print(f"[evaluate] wrote metrics.csv, summary.csv, summary.json to {out_dir}")
    for method, row in out["summary"].items():
        print(f"  {row['report_name']}: EM={row['answer_em']} F1={row['answer_f1']} "
              f"coverage={row['coverage_overall']} correct_abstain={row['correct_abstention_rate']}")


if __name__ == "__main__":
    main()
