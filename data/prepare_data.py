"""
data/prepare_data.py --config configs/experiment.yaml --corpus <path to corpus.json>
                      --qa <path to MultiHopRAG.json> [--out_dir data/] [--force]

Processes the MultiHop-RAG dataset (Implementation Specification section 3):
  - Builds one shared corpus of chunks (chunk_tokens / chunk_overlap_tokens
    from the config, using the actual embedding model's tokenizer).
  - Normalizes question_type into the four MultiHop-RAG categories.
  - Samples, with the config's fixed seed, a debug set (independent, never
    entering the official test set) and the official test set (60 non-null,
    stratified 20/20/20 across Inference/Comparison/Temporal, + 20 Null).
  - Maps each gold evidence fact to a chunk_id where possible (coverage
    proxy); unmapped facts are recorded as "unknown", never silently dropped
    or claimed as covered.
  - Writes data/corpus_chunks.jsonl, data/cases_{debug,test}.jsonl,
    data/eval_metadata_{debug,test}.jsonl, and freezes data/test_ids.json.

Gold answers / evidence / question_type are written ONLY to the eval_metadata
files, never to the cases files that the pipeline actually reads (section 3.1
"推理与评估分离" / inference-evaluation separation).

Dataset download: this script does not fetch the dataset itself. The GitHub
repo (yixuantt/MultiHop-RAG) no longer carries a dataset/ folder in its
current history, so download the two files straight from Hugging Face:
    curl -L -f -o data/raw/corpus.json \
      https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json
    curl -L -f -o data/raw/MultiHopRAG.json \
      https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json
  (see README.md section 2 for a huggingface_hub fallback if curl is blocked)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict

import yaml

CORPUS_ID = "multihop_rag"  # single shared corpus_id for every case (one shared index)

# Known variants seen in the public dataset / downstream re-releases; matched
# case-insensitively and by substring so small naming differences don't break
# the pipeline. If none match for a given record, the record is skipped and
# counted, and the final summary tells you so explicitly (nothing is guessed).
QUESTION_TYPE_PATTERNS = {
    "inference_query": ["inference"],
    "comparison_query": ["comparison"],
    "temporal_query": ["temporal"],
    "null_query": ["null"],
}

BODY_TEXT_KEYS = ["body", "text", "content", "article", "article_text", "full_text"]
TITLE_KEYS = ["title"]
URL_KEYS = ["url", "link"]
PUBLISHED_KEYS = ["published_at", "date", "publish_date"]


def stable_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()
    return h[:length]


def normalize_question_type(raw: str) -> str | None:
    if not raw:
        return None
    low = raw.strip().lower()
    for canonical, patterns in QUESTION_TYPE_PATTERNS.items():
        if any(p in low for p in patterns):
            return canonical
    return None


def first_present(d: dict, keys: list[str], default=""):
    for k in keys:
        if k in d and d[k]:
            return d[k]
    return default


def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


_QUOTE_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def normalize_for_match(s: str) -> str:
    """Used ONLY to decide whether a gold fact is present in a chunk -- not
    for anything displayed. Case-insensitive and unifies typographic
    quotes/dashes to their plain-ASCII equivalents, since the evidence_list
    'fact' field and the corpus article text can differ in exactly these
    cosmetic ways despite describing the same sentence."""
    return normalize_whitespace(s).lower().translate(_QUOTE_MAP)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_article(tokenizer, document_id: str, title: str, body: str, chunk_tokens: int, overlap_tokens: int):
    """
    Sliding-window chunking over the embedding model's own tokenizer, sliced
    directly from the ORIGINAL article text via character offsets -- NOT
    reconstructed with tokenizer.decode(). WordPiece decode is lossy (drops
    original spacing/quote-style/casing), which silently broke gold-evidence
    substring matching in map_evidence_to_chunks() (every chunk's text
    subtly differed from the original article, so a verbatim "fact" string
    almost never matched). Slicing the real text by offsets preserves it
    exactly, as long as the tokenizer is a fast (Rust-backed) one that
    supports return_offsets_mapping.
    """
    encoding = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    if len(offsets) == 0:
        return []
    chunks = []
    step = max(1, chunk_tokens - overlap_tokens)
    start = 0
    idx = 0
    n = len(offsets)
    while start < n:
        end = min(start + chunk_tokens, n)
        window_offsets = offsets[start:end]
        # skip any (0, 0) special/empty-token offsets defensively (shouldn't
        # occur with add_special_tokens=False, but never trust silently)
        real = [o for o in window_offsets if o[1] > o[0]]
        if not real:
            break
        char_start = real[0][0]
        char_end = real[-1][1]
        text = body[char_start:char_end]
        chunk_id = stable_id(document_id, str(idx))
        chunks.append(
            {
                "corpus_id": CORPUS_ID,
                "document_id": document_id,
                "chunk_id": chunk_id,
                "title": title,
                "text": text,
            }
        )
        idx += 1
        if end >= n:
            break
        start += step
    return chunks


def build_corpus_chunks(corpus_records: list[dict], tokenizer, chunk_tokens: int, overlap_tokens: int):
    all_chunks = []
    doc_id_by_title = {}
    missing_body_count = 0
    for rec in corpus_records:
        title = normalize_whitespace(first_present(rec, TITLE_KEYS))
        body = first_present(rec, BODY_TEXT_KEYS)
        if not body:
            missing_body_count += 1
            continue
        url = first_present(rec, URL_KEYS)
        published = first_present(rec, PUBLISHED_KEYS)
        document_id = stable_id(title, url, str(published))
        doc_id_by_title.setdefault(title.lower(), document_id)
        all_chunks.extend(chunk_article(tokenizer, document_id, title, body, chunk_tokens, overlap_tokens))
    if missing_body_count:
        print(
            f"[prepare_data] WARNING: {missing_body_count} corpus records had no recognized "
            f"body-text field (tried {BODY_TEXT_KEYS}). They were skipped. Inspect "
            f"corpus.json's actual keys if this number is large.",
            file=sys.stderr,
        )
    return all_chunks, doc_id_by_title


def map_evidence_to_chunks(evidence_list: list[dict], doc_id_by_title: dict, chunks_by_document: dict):
    """Gold-evidence coverage proxy: match each gold fact's source title to a
    document, then find a chunk whose text contains the fact (normalized
    whitespace substring match). Unmapped facts are marked 'unknown', never
    silently assumed covered (section 3.1 Evidence mapping)."""
    mapped = []
    for ev in evidence_list:
        title = normalize_whitespace(ev.get("title", ""))
        fact = normalize_whitespace(ev.get("fact", ""))
        document_id = doc_id_by_title.get(title.lower())
        chunk_id = "unknown"
        if document_id and document_id in chunks_by_document:
            fact_norm = normalize_for_match(fact)
            for c in chunks_by_document[document_id]:
                if fact_norm and fact_norm in normalize_for_match(c["text"]):
                    chunk_id = c["chunk_id"]
                    break
        mapped.append(
            {
                "title": ev.get("title"),
                "fact": ev.get("fact"),
                "document_id": document_id or "unknown",
                "chunk_id": chunk_id,
            }
        )
    return mapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--corpus", required=True, help="path to corpus.json")
    ap.add_argument("--qa", required=True, help="path to MultiHopRAG.json")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--force", action="store_true", help="allow re-sampling even if test_ids.json already exists")
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if config.get("dataset") not in (None, "multihop_rag"):
        print(f"[prepare_data] ERROR: this script only supports MultiHop-RAG, got dataset={config.get('dataset')!r}")
        sys.exit(1)

    test_ids_path = os.path.join(args.out_dir, "test_ids.json")
    if os.path.exists(test_ids_path) and not args.force:
        print(
            f"[prepare_data] {test_ids_path} already exists. Per spec section 3, the frozen "
            f"test/debug case_id lists must not be replaced after the fact. Pass --force to "
            f"deliberately re-sample (this invalidates any prior results)."
        )
        sys.exit(1)

    seed = config["seed"]
    rng = random.Random(seed)

    print("[prepare_data] loading corpus and QA files...")
    corpus_records = load_json(args.corpus)
    qa_records = load_json(args.qa)
    print(f"[prepare_data] loaded {len(corpus_records)} corpus records, {len(qa_records)} QA records")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["embedding_model"], use_fast=True)
    if not tokenizer.is_fast:
        print(
            "[prepare_data] ERROR: need a fast (Rust-backed) tokenizer for offset-mapping-based "
            "chunking (see chunk_article's docstring for why). The tokenizer loaded for "
            f"{config['embedding_model']!r} is not fast. Try `pip install -U tokenizers transformers`."
        )
        sys.exit(1)

    chunks, doc_id_by_title = build_corpus_chunks(
        corpus_records, tokenizer, config["chunk_tokens"], config["chunk_overlap_tokens"]
    )
    chunks_by_document = defaultdict(list)
    for c in chunks:
        chunks_by_document[c["document_id"]].append(c)
    print(f"[prepare_data] built {len(chunks)} chunks over {len(chunks_by_document)} documents")

    # --- bucket QA records by normalized question_type ---
    buckets = defaultdict(list)
    unrecognized_type_count = 0
    for rec in qa_records:
        qtype = normalize_question_type(rec.get("question_type", ""))
        if qtype is None:
            unrecognized_type_count += 1
            continue
        buckets[qtype].append(rec)
    if unrecognized_type_count:
        print(
            f"[prepare_data] WARNING: {unrecognized_type_count} QA records had an unrecognized "
            f"question_type and were excluded from sampling.",
            file=sys.stderr,
        )
    for qtype in QUESTION_TYPE_PATTERNS:
        print(f"[prepare_data]   {qtype}: {len(buckets[qtype])} available")

    non_null_types = ["inference_query", "comparison_query", "temporal_query"]
    per_category = config["sampling"]["non_null_per_category"]
    null_count = config["sampling"]["null_count"]
    debug_count = config["sampling"]["debug_count"]

    for t in non_null_types + ["null_query"]:
        if len(buckets[t]) == 0:
            print(f"[prepare_data] ERROR: no records found for question_type={t}; cannot sample.")
            sys.exit(1)

    # Debug set: drawn from the full pool (all types), excluded from everything after.
    all_records = [r for t in buckets for r in buckets[t]]
    rng.shuffle(all_records)
    debug_records = all_records[:debug_count]
    debug_record_keys = {id(r) for r in debug_records}

    def remaining(bucket):
        return [r for r in bucket if id(r) not in debug_record_keys]

    test_non_null = []
    for t in non_null_types:
        pool = remaining(buckets[t])
        rng.shuffle(pool)
        if len(pool) < per_category:
            print(f"[prepare_data] ERROR: only {len(pool)} records left for {t} after removing debug set, need {per_category}.")
            sys.exit(1)
        test_non_null.extend((t, r) for r in pool[:per_category])

    null_pool = remaining(buckets["null_query"])
    rng.shuffle(null_pool)
    if len(null_pool) < null_count:
        print(f"[prepare_data] ERROR: only {len(null_pool)} null records left, need {null_count}.")
        sys.exit(1)
    test_null = [("null_query", r) for r in null_pool[:null_count]]

    # --- emit cases / eval metadata / test_ids ---
    os.makedirs(args.out_dir, exist_ok=True)

    def record_to_case_and_metadata(qtype, rec):
        question = rec.get("query", "")
        case_id = stable_id("qa", question)
        question_id = case_id  # MultiHop-RAG has a single flat mapping (no distractor-vs-full split like HotpotQA)
        answerable_in_corpus = qtype != "null_query"
        gold_evidence = (
            map_evidence_to_chunks(rec.get("evidence_list", []), doc_id_by_title, chunks_by_document)
            if answerable_in_corpus
            else []
        )
        case = {"case_id": case_id, "question": question, "corpus_id": CORPUS_ID}
        metadata = {
            "case_id": case_id,
            "question_id": question_id,
            "gold_answer": rec.get("answer"),
            "gold_evidence": gold_evidence,
            "answerable_in_corpus": answerable_in_corpus,
            "question_type": qtype,
        }
        return case, metadata

    def write_split(name, typed_records):
        cases_path = os.path.join(args.out_dir, f"cases_{name}.jsonl")
        meta_path = os.path.join(args.out_dir, f"eval_metadata_{name}.jsonl")
        case_ids = []
        with open(cases_path, "w") as fc, open(meta_path, "w") as fm:
            for qtype, rec in typed_records:
                case, meta = record_to_case_and_metadata(qtype, rec)
                fc.write(json.dumps(case) + "\n")
                fm.write(json.dumps(meta) + "\n")
                case_ids.append(case["case_id"])
        return case_ids

    debug_typed = []
    for r in debug_records:
        qtype = normalize_question_type(r.get("question_type", "")) or "unknown"
        debug_typed.append((qtype, r))

    debug_ids = write_split("debug", debug_typed)
    test_ids = write_split("test", test_non_null + test_null)

    corpus_chunks_path = os.path.join(args.out_dir, "corpus_chunks.jsonl")
    with open(corpus_chunks_path, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    with open(test_ids_path, "w") as f:
        json.dump({"seed": seed, "debug": debug_ids, "test": test_ids}, f, indent=2)

    unmapped_evidence = 0
    total_evidence = 0
    for _, meta_file in [("debug", "eval_metadata_debug.jsonl"), ("test", "eval_metadata_test.jsonl")]:
        with open(os.path.join(args.out_dir, meta_file)) as f:
            for line in f:
                m = json.loads(line)
                for ev in m["gold_evidence"]:
                    total_evidence += 1
                    if ev["chunk_id"] == "unknown":
                        unmapped_evidence += 1

    print(f"[prepare_data] done. debug={len(debug_ids)} test={len(test_ids)} chunks={len(chunks)}")
    print(
        f"[prepare_data] gold evidence coverage proxy: {total_evidence - unmapped_evidence}/{total_evidence} "
        f"facts mapped to a chunk ({unmapped_evidence} unmapped -> marked 'unknown', may need manual review "
        f"per spec section 3.1)."
    )


if __name__ == "__main__":
    main()
