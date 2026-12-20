"""
Unified naming and configuration registry.

This module is the ONLY place the four method configs, the scene labels and
the ABSTAIN token are defined (Implementation Specification section 2).
Every other module imports from here instead of re-declaring these strings,
so there is exactly one place to look up or change the registry.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodConfig:
    config_id: str
    report_name: str
    use_sufficiency_check: bool
    iterative_retrieval: bool
    query_strategy: str  # "original_query" | "gap_guided"


METHOD_REGISTRY = {
    "basic_rag": MethodConfig(
        config_id="basic_rag",
        report_name="Basic RAG",
        use_sufficiency_check=False,
        iterative_retrieval=False,
        query_strategy="original_query",
    ),
    "sufficiency_rag": MethodConfig(
        config_id="sufficiency_rag",
        report_name="RAG with Sufficiency Checking",
        use_sufficiency_check=True,
        iterative_retrieval=False,
        query_strategy="original_query",
    ),
    "gap_guided_rag": MethodConfig(
        config_id="gap_guided_rag",
        report_name="Gap-Guided Iterative RAG",
        use_sufficiency_check=True,
        iterative_retrieval=True,
        query_strategy="gap_guided",
    ),
    "fixed_query_rag": MethodConfig(
        config_id="fixed_query_rag",
        report_name="Fixed-Query Iterative RAG",
        use_sufficiency_check=True,
        iterative_retrieval=True,
        query_strategy="original_query",
    ),
}

METHOD_ORDER = ["basic_rag", "sufficiency_rag", "gap_guided_rag", "fixed_query_rag"]

# Scene labels (Implementation Spec section 6 / Research Plan section 4.1)
SCENE_INITIALLY_SUFFICIENT = "initially_sufficient"
SCENE_RECOVERABLE_INSUFFICIENCY = "recoverable_insufficiency"
SCENE_UNANSWERABLE_IN_CORPUS = "unanswerable_in_corpus"
SCENE_UNKNOWN = "unknown"

VALID_SCENES = {
    SCENE_INITIALLY_SUFFICIENT,
    SCENE_RECOVERABLE_INSUFFICIENCY,
    SCENE_UNANSWERABLE_IN_CORPUS,
    SCENE_UNKNOWN,
}

ABSTAIN = "ABSTAIN"


def report_name_for(config_id: str) -> str:
    """Map a machine-readable config ID back to the full report name."""
    return METHOD_REGISTRY[config_id].report_name
