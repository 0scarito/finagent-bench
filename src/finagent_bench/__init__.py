"""finagent-bench: inspect_ai evaluation harness for finance tasks."""

from finagent_bench.ratemath import RateQuestion, generate_questions
from finagent_bench.scoring import (
    answer_includes,
    extract_last_number,
    extract_numbers,
    numbers_match,
    numeric_match,
)
from finagent_bench.tasks import financebench, rate_math

__version__ = "0.1.0"

__all__ = [
    "RateQuestion",
    "generate_questions",
    "extract_last_number",
    "extract_numbers",
    "numbers_match",
    "numeric_match",
    "answer_includes",
    "rate_math",
    "financebench",
    "__version__",
]
