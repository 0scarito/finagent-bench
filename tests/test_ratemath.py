"""Generator determinism + independent recomputation of every answer."""

import datetime as dt
import math

from finagent_bench.ratemath import generate_questions

# ---------------------------------------------------------------------------
# Independent reference implementations (deliberately re-derived here, not
# imported from the package, so a bug in the generator's math is caught).
# ---------------------------------------------------------------------------


def _ref_days_30_360(start: dt.date, end: dt.date) -> int:
    d1 = min(start.day, 30)
    d2 = end.day
    if d2 == 31 and d1 == 30:
        d2 = 30
    return (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)


def _reference_answer(q) -> float:
    p = q.params
    if q.category == "simple_interest":
        return p["principal"] * p["rate"] * p["years"]
    if q.category == "compound_interest":
        return p["principal"] * (1.0 + p["rate"] / p["m"]) ** (p["m"] * p["years"])
    if q.category == "day_count_accrual":
        start = dt.date.fromisoformat(p["start"])
        end = dt.date.fromisoformat(p["end"])
        if p["convention"] == "ACT/360":
            days = (end - start).days
        else:
            days = _ref_days_30_360(start, end)
        return p["notional"] * p["rate"] * days / 360.0
    if q.category == "forward_rate":
        growth = (1.0 + p["s2"]) ** p["t2"] / (1.0 + p["s1"]) ** p["t1"]
        return (growth ** (1.0 / (p["t2"] - p["t1"])) - 1.0) * 100.0
    if q.category == "annuity_payment":
        r = p["rate"] / 12.0
        n = p["n_months"]
        return p["principal"] * r / (1.0 - (1.0 + r) ** (-n))
    if q.category == "bond_price":
        y, n = p["yield"], p["n_years"]
        coupon = p["coupon"] * p["face"]
        # brute-force discounting instead of the closed-form annuity factor
        return sum(coupon / (1.0 + y) ** t for t in range(1, n + 1)) + p["face"] / (1.0 + y) ** n
    raise AssertionError(f"unknown category {q.category}")


def test_generates_25_questions_with_expected_categories():
    questions = generate_questions(seed=42)
    assert len(questions) == 25
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.category] = counts.get(q.category, 0) + 1
    assert counts == {
        "simple_interest": 4,
        "compound_interest": 4,
        "day_count_accrual": 5,
        "forward_rate": 4,
        "annuity_payment": 4,
        "bond_price": 4,
    }
    assert [q.qid for q in questions] == [f"rm-{i:03d}" for i in range(1, 26)]


def test_same_seed_is_deterministic():
    a = generate_questions(seed=7)
    b = generate_questions(seed=7)
    assert a == b  # frozen dataclasses compare by value


def test_different_seeds_differ():
    a = generate_questions(seed=1)
    b = generate_questions(seed=2)
    assert [q.text for q in a] != [q.text for q in b]


def test_answers_match_independent_recomputation():
    for seed in (1, 42, 2026):
        for q in generate_questions(seed=seed):
            expected = _reference_answer(q)
            assert math.isclose(q.answer, expected, rel_tol=1e-9), (
                f"{q.qid} ({q.category}): generator={q.answer} reference={expected}"
            )


def test_answers_are_finite_and_positive():
    for q in generate_questions(seed=42):
        assert math.isfinite(q.answer)
        assert q.answer > 0
