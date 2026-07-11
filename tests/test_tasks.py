"""Task construction + end-to-end smoke evals with inspect's mock model."""

import os

import pytest

from finagent_bench.financebench import record_to_sample
from finagent_bench.ratemath import generate_questions
from finagent_bench.tasks import financebench, rate_math

os.environ.setdefault("INSPECT_DISPLAY", "none")


# ---------------------------------------------------------------------------
# Construction (no model calls)
# ---------------------------------------------------------------------------


def test_rate_math_task_has_25_samples():
    t = rate_math()
    samples = list(t.dataset)
    assert len(samples) == 25
    for s in samples:
        assert float(s.target) > 0  # every target parses as a positive float
        assert s.metadata is not None and "category" in s.metadata


def test_rate_math_limit_selects_prefix():
    t = rate_math(limit=5)
    samples = list(t.dataset)
    assert len(samples) == 5
    assert [s.id for s in samples] == [f"rm-{i:03d}" for i in range(1, 6)]


def test_financebench_record_to_sample_offline():
    record = {
        "financebench_id": "financebench_id_00001",
        "company": "ExampleCo",
        "doc_name": "EXAMPLECO_2023_10K",
        "question_type": "metrics-generated",
        "question": "What was FY2023 total revenue?",
        "answer": "$12.5 billion",
        "evidence": [{"evidence_text": "Total revenue was $12,500 million in fiscal 2023."}],
    }
    sample = record_to_sample(record)
    assert sample.id == "financebench_id_00001"
    assert "Total revenue was $12,500 million" in sample.input
    assert "What was FY2023 total revenue?" in sample.input
    assert sample.target == "$12.5 billion"
    assert sample.metadata["company"] == "ExampleCo"


# ---------------------------------------------------------------------------
# End-to-end smoke with mockllm (network-free)
# ---------------------------------------------------------------------------


def _accuracy(log) -> float:
    scores = log.results.scores
    assert scores, "eval log has no scores"
    return scores[0].metrics["accuracy"].value


def test_rate_math_eval_smoke_with_mockllm(tmp_path):
    """The harness runs end-to-end and produces a scored log with the mock model."""
    from inspect_ai import eval as inspect_eval

    logs = inspect_eval(
        rate_math(limit=3),
        model="mockllm/model",
        log_dir=str(tmp_path),
        display="none",
    )
    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success"
    assert log.results.total_samples == 3
    # mockllm's canned output contains no valid number -> everything incorrect
    assert _accuracy(log) == 0.0


def test_rate_math_eval_scores_correct_answers_as_correct(tmp_path):
    """Feeding the exact answers through mockllm custom outputs yields accuracy 1.0."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    questions = generate_questions(seed=42)[:3]
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content("mockllm/model", f"The answer is {q.answer!r}.")
            for q in questions
        ],
    )
    logs = inspect_eval(
        rate_math(limit=3),
        model=model,
        log_dir=str(tmp_path),
        display="none",
        max_samples=1,  # serialize samples so custom outputs align with questions
    )
    log = logs[0]
    assert log.status == "success"
    assert _accuracy(log) == 1.0


@pytest.mark.network
def test_financebench_loads_from_huggingface():
    t = financebench(limit=3)
    samples = list(t.dataset)
    assert len(samples) == 3
    for s in samples:
        assert "Question:" in s.input
        assert s.target  # every record has a gold answer
