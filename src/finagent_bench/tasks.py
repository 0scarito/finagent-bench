"""inspect_ai Task definitions for finagent-bench."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate, system_message

from finagent_bench.ratemath import generate_questions
from finagent_bench.scoring import answer_includes, numeric_match

RATE_MATH_SYSTEM = (
    "You are a precise fixed-income calculator. Work step by step if needed, "
    "but end your response with the final numeric answer alone on the last line."
)

FINANCEBENCH_SYSTEM = (
    "You answer questions about company filings using only the provided evidence."
)


@task
def rate_math(limit: int | None = None, seed: int = 42, rel_tol: float = 1e-3) -> Task:
    """Exact-answer rate math: interest, day counts, forwards, annuities, bonds.

    Args:
        limit: Use only the first ``limit`` questions (all 25 by default).
        seed: Generator seed — same seed, same 25 questions.
        rel_tol: Relative tolerance for numeric scoring.
    """
    questions = generate_questions(seed=seed)
    if limit is not None:
        questions = questions[:limit]
    samples = [
        Sample(
            id=q.qid,
            input=q.text,
            target=repr(q.answer),
            metadata={"category": q.category, **q.params},
        )
        for q in questions
    ]
    return Task(
        dataset=MemoryDataset(samples=samples, name="rate_math"),
        solver=[system_message(RATE_MATH_SYSTEM), generate()],
        scorer=numeric_match(rel_tol=rel_tol),
    )


@task
def financebench(limit: int | None = None, grader: str | None = None) -> Task:
    """FinanceBench open-sample QA over 10-K/10-Q evidence excerpts.

    Args:
        limit: Use only the first ``limit`` records (~150 by default).
        grader: Optional grader model (e.g. ``anthropic/claude-sonnet-4-5``) to
            switch from the rough inclusion heuristic to model-graded QA.
            The grader's provider API key must be set in the environment.
    """
    from finagent_bench.financebench import load_financebench

    dataset = load_financebench(limit=limit)
    if grader is not None:
        from inspect_ai.scorer import model_graded_qa

        scorer = model_graded_qa(model=grader)
    else:
        scorer = answer_includes()
    return Task(
        dataset=dataset,
        solver=[system_message(FINANCEBENCH_SYSTEM), generate()],
        scorer=scorer,
    )
