"""Scorers: numeric-tolerance matching and a rough answer-inclusion heuristic.

The numeric helpers (:func:`extract_last_number`, :func:`extract_numbers`,
:func:`numbers_match`) are pure functions so they can be unit-tested without
any inspect_ai machinery; the ``@scorer`` factories wrap them.
"""

from __future__ import annotations

import math
import re

from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState

__all__ = [
    "extract_last_number",
    "extract_numbers",
    "numbers_match",
    "numeric_match",
    "answer_includes",
]

# Numbers with optional sign, thousands separators, decimals, scientific notation.
_NUMBER_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
)


def extract_numbers(text: str) -> list[float]:
    """Extract every numeric literal from ``text`` (commas stripped)."""
    values = []
    for raw in _NUMBER_RE.findall(text):
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:  # pragma: no cover - regex should prevent this
            continue
    return values


def extract_last_number(text: str) -> float | None:
    """Return the last numeric literal in ``text``, or ``None`` if there is none.

    "Last number wins" is the convention for final answers: models typically
    end with the result even after showing intermediate work.
    """
    numbers = extract_numbers(text)
    return numbers[-1] if numbers else None


def numbers_match(value: float, target: float, rel_tol: float = 1e-3) -> bool:
    """True when ``value`` is within relative tolerance of ``target``.

    An absolute tolerance of 1e-9 guards targets at (or near) zero.
    """
    return math.isclose(value, target, rel_tol=rel_tol, abs_tol=1e-9)


@scorer(metrics=[accuracy(), stderr()])
def numeric_match(rel_tol: float = 1e-3):
    """Score by extracting the last number of the completion vs. a float target."""

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        value = extract_last_number(completion)
        if value is None:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation="No numeric value found in completion.",
            )
        expected = float(target.text)
        correct = numbers_match(value, expected, rel_tol=rel_tol)
        return Score(
            value=CORRECT if correct else INCORRECT,
            answer=str(value),
            explanation=f"extracted={value!r} target={expected!r} rel_tol={rel_tol}",
        )

    return score


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


@scorer(metrics=[accuracy(), stderr()])
def answer_includes(rel_tol: float = 1e-2):
    """Rough heuristic scorer for free-form QA with a gold reference answer.

    If the gold answer contains numbers, the completion is correct when any
    completion number matches any gold number within ``rel_tol``. Otherwise it
    falls back to a case-insensitive substring check. This is deliberately
    lenient/noisy — use ``model_graded_qa`` with a grader model for real runs.
    """

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        gold = target.text
        gold_numbers = extract_numbers(gold)
        if gold_numbers:
            completion_numbers = extract_numbers(completion)
            hit = any(
                numbers_match(c, g, rel_tol=rel_tol)
                for g in gold_numbers
                for c in completion_numbers
            )
            explanation = f"numeric heuristic: gold={gold_numbers} vs completion numbers"
        else:
            hit = _normalize(gold) in _normalize(completion)
            explanation = "substring heuristic (no numbers in gold answer)"
        return Score(
            value=CORRECT if hit else INCORRECT,
            answer=completion[:200],
            explanation=explanation,
        )

    return score
