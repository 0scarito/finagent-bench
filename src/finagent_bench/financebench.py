"""FinanceBench (PatronusAI open sample) → inspect_ai dataset.

Loads the ~150-question open-source slice of FinanceBench from HuggingFace
(``PatronusAI/financebench``): QA pairs over 10-K/10-Q evidence excerpts.
The conversion from a raw record to a :class:`Sample` is a pure function so
it can be tested offline with fake records.
"""

from __future__ import annotations

from typing import Any

from inspect_ai.dataset import MemoryDataset, Sample

__all__ = ["record_to_sample", "load_financebench"]

HF_DATASET = "PatronusAI/financebench"

PROMPT_TEMPLATE = """\
You are a financial analyst. Answer the question using only the evidence below,
which is excerpted from a company filing (10-K/10-Q/8-K or earnings report).
Be concise and include exact figures where relevant.

Evidence:
{evidence}

Question: {question}
"""


def _evidence_text(record: dict[str, Any]) -> str:
    """Pull evidence text out of a record, tolerating schema variations."""
    evidence = record.get("evidence")
    if isinstance(evidence, list):
        parts = []
        for item in evidence:
            if isinstance(item, dict):
                parts.append(str(item.get("evidence_text", "")))
            else:
                parts.append(str(item))
        return "\n\n".join(p for p in parts if p.strip())
    if isinstance(evidence, str):
        return evidence
    return ""


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one raw FinanceBench record into an inspect_ai Sample."""
    evidence = _evidence_text(record) or "(no evidence text provided)"
    input_text = PROMPT_TEMPLATE.format(evidence=evidence, question=record.get("question", ""))
    return Sample(
        id=record.get("financebench_id"),
        input=input_text,
        target=str(record.get("answer", "")),
        metadata={
            "company": record.get("company"),
            "doc_name": record.get("doc_name"),
            "question_type": record.get("question_type"),
        },
    )


def load_financebench(limit: int | None = None) -> MemoryDataset:
    """Download the open FinanceBench sample and return it as a MemoryDataset.

    Requires network access (HuggingFace hub) on first call; cached afterwards.
    """
    from datasets import load_dataset  # deferred: heavy import, network on first use

    dataset = load_dataset(HF_DATASET, split="train")
    records = list(dataset)
    if limit is not None:
        records = records[:limit]
    return MemoryDataset(
        samples=[record_to_sample(r) for r in records],
        name="financebench",
    )
