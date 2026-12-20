# CS5100 RAG Project -- Implementation

Implements the four-config, training-free RAG study described in
*Research & Experiment Plan* and *02 Implementation Specification*:
`basic_rag`, `sufficiency_rag`, `gap_guided_rag`, `fixed_query_rag`, run over
MultiHop-RAG, with a shared retriever, shared prompts, and one LangGraph-free
but behaviourally equivalent pipeline (`src/pipeline.py`).

## 0. Before you do anything else

Fill in `configs/experiment.yaml`:
```yaml
dataset: multihop_rag
llm_model: claude-haiku-5-5      # or whichever model your team confirms
llm_provider: anthropic
```
`run_experiments.py` refuses to start a real run until these are set, per spec
section 7 ("dataset 与 llm_model 未确认前不得启动正式实验").

## 1. Install dependencies

```bash
cd "/Users/chenchang/Repo/CS5100 final project"
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
(All commands below assume this directory as your working directory; the
path has a space in it, so keep it quoted exactly like this in every command.)

## 2. Get the dataset

This repo does **not** bundle the MultiHop-RAG data (609 articles + 2556 QA
pairs, ~12 MB). The GitHub repo (`yixuantt/MultiHop-RAG`) no longer ships a
`dataset/` folder in its current history, so download the two files directly
from the Hugging Face dataset repo instead:

```bash
cd "/Users/chenchang/Repo/CS5100 final project"
mkdir -p data/raw

curl -L -f -o data/raw/corpus.json \
  https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json

curl -L -f -o data/raw/MultiHopRAG.json \
  https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json

# sanity check: confirms both are valid JSON and roughly the expected size
ls -lh data/raw/corpus.json data/raw/MultiHopRAG.json
python3 -c "import json; print(len(json.load(open('data/raw/corpus.json'))), 'corpus records')"
python3 -c "import json; print(len(json.load(open('data/raw/MultiHopRAG.json'))), 'QA records')"
```
Expect ~6.8 MB / 609 records for `corpus.json` and ~5.2 MB / 2556 records for
`MultiHopRAG.json`. The `-f` flag makes `curl` fail loudly (instead of saving
an HTML error page) if the URL ever changes.

**If `curl` fails** (e.g. corporate proxy, SSL inspection), fall back to the
`huggingface_hub` Python client, which handles redirects/auth itself:
```bash
pip install huggingface_hub
python3 -c "
from huggingface_hub import hf_hub_download
import shutil, os
os.makedirs('data/raw', exist_ok=True)
for fname in ['corpus.json', 'MultiHopRAG.json']:
    path = hf_hub_download(repo_id='yixuantt/MultiHopRAG', filename=fname, repo_type='dataset')
    shutil.copy(path, f'data/raw/{fname}')
"
```

> **Note on field names:** `prepare_data.py` looks for the article body text
> under one of `body`/`text`/`content`/`article`/`article_text`/`full_text`.
> If it warns that many corpus records have no recognized body field, open
> `data/raw/corpus.json`, check the actual key name, and add it to
> `BODY_TEXT_KEYS` at the top of `data/prepare_data.py`.

## 3. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```
Never commit this key or put it in `configs/experiment.yaml` (`.gitignore`
already excludes `.env`).

## 4. Run, in this exact order (section 10 of the spec)

```bash
# a) Prepare data: chunking, stratified sampling (seed 42), evidence mapping.
#    Freezes data/test_ids.json -- do not re-run with --force once results exist.
python data/prepare_data.py --config configs/experiment.yaml \
    --corpus data/raw/corpus.json --qa data/raw/MultiHopRAG.json

# b) Unit tests (no API key / data needed -- fake retriever & LLM).
python -m pytest -q

# c) Debug smoke test (10 independent questions, real API, cheap).
python run_experiments.py --config configs/experiment.yaml --split debug

# d) Review results/<RUN_ID>/predictions.jsonl and failures.jsonl by hand.
#    Only once this looks right, run the official test split:
python run_experiments.py --config configs/experiment.yaml --split test

# e) Offline evaluation (fills in scene labels + all section-6 metrics).
python evaluate.py --results "results/${RUN_ID}/predictions.jsonl"
```

`run_experiments.py` prints `RUN_ID=...` at the end of each invocation --
use that value for `${RUN_ID}` above. Re-running the same command resumes:
previously **completed** `(case_id, method)` pairs are never re-run or
overwritten; only missing or previously-errored ones are retried.

## What gets produced

- `data/corpus_chunks.jsonl` -- the shared chunk index input
- `data/cases_{debug,test}.jsonl` -- inference inputs (no gold labels)
- `data/eval_metadata_{debug,test}.jsonl` -- gold answers/evidence (offline only)
- `data/test_ids.json` -- frozen case_id lists, seed=42
- `results/<RUN_ID>/predictions.jsonl` -- one line per (case_id, method), section 7.1 schema
- `results/<RUN_ID>/failures.jsonl` -- subset with status="error"
- `results/<RUN_ID>/manifest.json` -- actual model, embedding model, index build time, actual temperature used
- `results/<RUN_ID>/metrics.csv`, `summary.csv`, `summary.json` -- from `evaluate.py`

## A model-specific quirk you'll hit with Haiku 5.5 (and other 4.7+ models)

These models have "adaptive thinking" on by default, which **cannot be fully
disabled**, and thinking tokens **count against `max_tokens`** -- if the
budget is too small, the model can spend it all on hidden reasoning and
return zero visible text (you'll see a `status=error` with `stop_reason:
max_tokens` and `len=0 chars` in the error message). They also reject any
non-default `temperature`/`top_p`/`top_k` with an error.

`src/llm_client.py` handles both automatically and records what actually
happened in `manifest.json`'s `actual_llm_params_used` (never silently
pretends `temperature: 0` was honored, per spec section 7):
- drops `temperature` after the first rejected call (cached, not retried every time)
- sends `output_config: {"effort": "low"}` (config key `effort:`) to reduce
  how many tokens thinking eats into, falling back to omitting it if the
  model/SDK version doesn't recognize it either

If you still see truncated/empty checker output after this, raise
`max_tokens_checker` further in `configs/experiment.yaml` -- there's no way
to turn thinking off entirely for these models, only to budget more room
around it.

## Known simplifications (fix before treating results as final)

- `evaluate.py`'s `normalize_answer` is a baseline SQuAD-style normalizer
  (lowercase, strip punctuation/articles, basic yes/no folding). Spec section
  6 requires the team to review/fix this against real sample answers *before*
  the official test run, not after.
- `unsupported_answer_rate` always reports `null` here -- it requires an
  independent human or separate-judge verification pass this code cannot
  perform by itself (never fill it in from the same model being evaluated).
- Chunk decoding from the MiniLM WordPiece tokenizer is not perfectly
  whitespace-faithful to the original article text; acceptable for this
  project's scope but worth spot-checking a few chunks manually.
- Only MultiHop-RAG is implemented (per the team's choice); a HotpotQA path
  would need a separate `prepare_data.py` branch (per-question local index
  instead of one shared index).

## Estimated API cost

With `claude-haiku-5-5` ($0.10/$0.50 per 1M input/output tokens for prompts
under 100K tokens): roughly 90 questions x 4 methods x ~1-4 LLM calls each
≈ 900-1200 calls. Even at the increased `max_tokens_checker: 1024` /
`max_tokens_generate: 600` (most calls won't use the full budget), this is
still well under $1 total. See `manifest.json` after each run for the actual
`total_llm_calls_this_invocation`.
