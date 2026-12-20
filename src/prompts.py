"""
Fixed shared prompts used by every method configuration.

Per Implementation Specification 5.1, all four configs share the SAME
generator prompt (so answer format is identical and comparisons are fair),
and the checker prompt is also shared and read-only with respect to the
question + currently accumulated evidence (it must not use the model's own
memory to fill in facts not present in the evidence).

These are the literal templates actually sent to the API; do not silently
edit them without updating this file (the spec requires the actual template
used to be recorded here, not reconstructed after the fact).
"""

from .registry import ABSTAIN

GENERATOR_SYSTEM_PROMPT = (
    "You are a question-answering assistant in a retrieval-augmented "
    "generation (RAG) evaluation study. You will be given a question and a "
    "set of retrieved evidence passages. Answer using ONLY the information "
    "in the evidence. Do not use outside knowledge, and do not guess.\n\n"
    "If the evidence is sufficient to answer the question, give a concise "
    "answer (a short phrase or sentence, not a full paragraph).\n"
    f"If the evidence is NOT sufficient to answer the question, respond with "
    f"exactly the string: {ABSTAIN}\n\n"
    "Respond with the answer text only, nothing else (no explanation, no "
    "preamble)."
)

GENERATOR_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Evidence passages:\n{evidence_block}\n\n"
    f"Answer the question using only the evidence above. If insufficient, "
    f"respond with exactly: {ABSTAIN}"
)

CHECKER_SYSTEM_PROMPT = (
    "You are a strict sufficiency checker in a retrieval-augmented "
    "generation (RAG) evaluation study. You are given a question and a set "
    "of currently retrieved evidence passages. Decide whether the evidence "
    "is sufficient, by itself, to fully and correctly answer the question. "
    "Do NOT use any outside knowledge or your own memory to fill gaps -- "
    "judge only what is explicitly present in the evidence text.\n\n"
    "Respond with a single JSON object, and nothing else (no markdown code "
    "fences, no commentary), with exactly these two fields:\n"
    '{"sufficient": <true or false>, "missing_information": [<list of '
    "strings>]}\n\n"
    "Rules:\n"
    "- \"sufficient\" must be a JSON boolean (true/false), never a string.\n"
    '- If sufficient is true, "missing_information" MUST be an empty list.\n'
    '- If sufficient is false, "missing_information" MUST be a non-empty '
    "list of SHORT, specific missing facts, entities, or relations (each "
    "item under 12 words -- a noun phrase like 'Google's Q3 2023 revenue "
    "figure', not a full sentence or explanation). List at most 3 items, "
    "the most important ones first. Do not restate the question itself."
)

CHECKER_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Currently retrieved evidence:\n{evidence_block}\n\n"
    "Return only the JSON object described in the system prompt."
)

CHECKER_RETRY_SUFFIX = (
    "\n\nYour previous response could not be parsed as the required JSON "
    "object. Return ONLY the JSON object, with no markdown fences and no "
    "extra text."
)


def format_evidence_block(chunks: list[dict]) -> str:
    """
    chunks: list of dicts with at least {"chunk_id", "title", "text"}.
    Shared by both checker and generator so both see the identical
    representation of the accumulated evidence.
    """
    if not chunks:
        return "(no evidence retrieved yet)"
    lines = []
    for c in chunks:
        lines.append(f"[{c['chunk_id']}] ({c.get('title', '')})\n{c['text']}")
    return "\n\n".join(lines)
