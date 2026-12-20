"""
python run_experiments.py --config configs/experiment.yaml --split debug
python run_experiments.py --config configs/experiment.yaml --split test

Reads one config, runs all configured methods over the given split, supports
resuming interrupted/partially-failed runs by (case_id, method) primary key
(section 7.2): previously *completed* records are never re-run or
overwritten; missing or previously-errored records are (re-)attempted and
appended.

Each run is saved under results/<run_id>/ (run_id = UTC timestamp by
default) with: a frozen copy of the config, test_ids.json, the run manifest
(actual model, embedding model, dependency versions), predictions.jsonl and
a failures log. Index build time is recorded once in the manifest and is
never counted into any individual case's latency_s.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import time

import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import run_pipeline
from src.retriever import DocumentChunk, Retriever
from src.registry import METHOD_ORDER


def load_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def get_or_build_retriever(chunks_path: str, embedding_model: str, cache_dir: str = "data/.index_cache"):
    """
    FAISS/embedding index is expensive to rebuild; cache it on disk keyed by
    a hash of (chunk file contents + embedding model name), since all four
    methods and every run share the exact same index (spec section 3/4).
    """
    import pickle

    os.makedirs(cache_dir, exist_ok=True)
    with open(chunks_path, "rb") as f:
        content_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    cache_key = hashlib.sha256((content_hash + embedding_model).encode()).hexdigest()[:16]
    cache_path = os.path.join(cache_dir, f"retriever_{cache_key}.pkl")

    if os.path.exists(cache_path):
        print(f"[run_experiments] loading cached index from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    chunks = [DocumentChunk(**c) for c in load_jsonl(chunks_path)]
    print(f"[run_experiments] building index over {len(chunks)} chunks (this happens once, cached afterward)...")
    retriever = Retriever(chunks, embedding_model)
    print(f"[run_experiments] index build time: {retriever.index_build_time_s:.1f}s")
    with open(cache_path, "wb") as f:
        pickle.dump(retriever, f)
    return retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True, choices=["debug", "test"])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--methods", nargs="*", default=None, help="subset of methods to run; defaults to config['methods']")
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if not config.get("llm_model") or not config.get("llm_provider"):
        print(
            "[run_experiments] ERROR: llm_model / llm_provider are not set in "
            f"{args.config}. Per Implementation Specification section 7, a formal "
            "run must not start until these are confirmed and filled in."
        )
        sys.exit(1)

    if config["llm_provider"] != "anthropic":
        print(f"[run_experiments] ERROR: only llm_provider: anthropic is implemented in src/llm_client.py "
              f"(got {config['llm_provider']!r}). Add an adapter in src/llm_client.py for other providers.")
        sys.exit(1)

    methods = args.methods or config["methods"]
    for m in methods:
        if m not in METHOD_ORDER:
            print(f"[run_experiments] ERROR: unknown method {m!r}, must be one of {METHOD_ORDER}")
            sys.exit(1)

    cases_path = os.path.join(args.data_dir, f"cases_{args.split}.jsonl")
    chunks_path = os.path.join(args.data_dir, "corpus_chunks.jsonl")
    if not os.path.exists(cases_path) or not os.path.exists(chunks_path):
        print(f"[run_experiments] ERROR: missing {cases_path} or {chunks_path}. Run data/prepare_data.py first.")
        sys.exit(1)

    cases = load_jsonl(cases_path)

    run_id = args.run_id or datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(args.results_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    predictions_path = os.path.join(run_dir, "predictions.jsonl")
    failures_path = os.path.join(run_dir, "failures.jsonl")

    # --- resume support: never re-run or overwrite a previously COMPLETED (case_id, method) ---
    already_completed = set()
    if os.path.exists(predictions_path):
        for r in load_jsonl(predictions_path):
            if r["status"] == "completed":
                already_completed.add((r["case_id"], r["method"]))
        print(f"[run_experiments] resuming: {len(already_completed)} (case_id, method) pairs already completed")

    retriever = get_or_build_retriever(chunks_path, config["embedding_model"])

    from src.llm_client import AnthropicLLMClient

    max_tokens = max(config["max_tokens_checker"], config["max_tokens_generate"])
    llm_client = AnthropicLLMClient(
        model=config["llm_model"],
        temperature=config["temperature"],
        max_tokens=max_tokens,
        timeout_s=config["request_timeout_s"],
    )

    # manifest (written/updated every run so actual params used are always visible)
    manifest = {
        "run_id": run_id,
        "split": args.split,
        "config_path": os.path.abspath(args.config),
        "config_snapshot": config,
        "llm_model": config["llm_model"],
        "embedding_model": config["embedding_model"],
        "python_version": platform.python_version(),
        "n_cases": len(cases),
        "methods": methods,
        "index_build_time_s": retriever.index_build_time_s,
        "started_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f)

    tasks = [(case, method) for case in cases for method in methods if (case["case_id"], method) not in already_completed]
    print(f"[run_experiments] {len(tasks)} (case, method) pairs to run (of {len(cases) * len(methods)} total)")

    n_errors = 0
    with open(predictions_path, "a") as fpred, open(failures_path, "a") as ffail:
        for case, method in tqdm(tasks):
            result = run_pipeline(case, method, retriever, llm_client, config)
            fpred.write(json.dumps(result) + "\n")
            fpred.flush()
            if result["status"] == "error":
                n_errors += 1
                ffail.write(json.dumps(result) + "\n")
                ffail.flush()

    manifest["finished_at"] = datetime.datetime.utcnow().isoformat() + "Z"
    manifest["n_errors_this_invocation"] = n_errors
    manifest["actual_llm_params_used"] = llm_client.actual_params_used
    manifest["total_llm_calls_this_invocation"] = llm_client.total_calls
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[run_experiments] done. {len(tasks) - n_errors} completed, {n_errors} errors this invocation.")
    print(f"[run_experiments] results: {predictions_path}")
    print(f"[run_experiments] RUN_ID={run_id}")


if __name__ == "__main__":
    main()
