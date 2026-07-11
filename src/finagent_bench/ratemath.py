"""Seeded generator of exact-answer fixed-income / rate-math questions.

Every question carries its input parameters in ``params`` so tests can
recompute the answer independently. All randomness flows through a single
``random.Random(seed)`` instance, so a given seed always yields the identical
question set (text, parameters, and answers).
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field

__all__ = ["RateQuestion", "generate_questions", "days_30_360", "days_actual"]

#: (category, count) — totals 25.
CATEGORY_COUNTS: tuple[tuple[str, int], ...] = (
    ("simple_interest", 4),
    ("compound_interest", 4),
    ("day_count_accrual", 5),
    ("forward_rate", 4),
    ("annuity_payment", 4),
    ("bond_price", 4),
)

_INSTRUCTION = "Respond with the numeric answer only, no units and no symbols."


@dataclass(frozen=True)
class RateQuestion:
    """One exact-answer question."""

    qid: str
    category: str
    text: str
    answer: float
    params: dict = field(default_factory=dict)


def days_actual(start: dt.date, end: dt.date) -> int:
    """Actual day count between two dates."""
    return (end - start).days


def days_30_360(start: dt.date, end: dt.date) -> int:
    """30/360 US (bond basis) day count."""
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _simple_interest(rng: random.Random, qid: str) -> RateQuestion:
    principal = rng.randrange(10_000, 250_001, 5_000)
    rate_pct = rng.randrange(100, 801) / 100  # 1.00% .. 8.00%
    years = rng.choice([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    answer = principal * (rate_pct / 100) * years
    text = (
        f"A deposit of {principal:,} earns simple interest at an annual rate of "
        f"{rate_pct:.2f}% for {years:g} years. What is the total interest earned? "
        + _INSTRUCTION
    )
    params = {"principal": principal, "rate": rate_pct / 100, "years": years}
    return RateQuestion(qid, "simple_interest", text, answer, params)


def _compound_interest(rng: random.Random, qid: str) -> RateQuestion:
    principal = rng.randrange(5_000, 100_001, 1_000)
    rate_pct = rng.randrange(100, 901) / 100
    freq_name, m = rng.choice(
        [("annually", 1), ("semi-annually", 2), ("quarterly", 4), ("monthly", 12)]
    )
    years = rng.randint(1, 10)
    rate = rate_pct / 100
    answer = principal * (1 + rate / m) ** (m * years)
    text = (
        f"An investment of {principal:,} grows at an annual rate of {rate_pct:.2f}% "
        f"compounded {freq_name} for {years} years. What is the future value? " + _INSTRUCTION
    )
    params = {"principal": principal, "rate": rate, "m": m, "years": years}
    return RateQuestion(qid, "compound_interest", text, answer, params)


def _day_count_accrual(rng: random.Random, qid: str) -> RateQuestion:
    notional = rng.randrange(1_000_000, 10_000_001, 500_000)
    rate_pct = rng.randrange(150, 651) / 100
    start = dt.date(2025, rng.randint(1, 6), rng.randint(1, 28))
    end = start + dt.timedelta(days=rng.randint(30, 270))
    convention = rng.choice(["ACT/360", "30/360"])
    rate = rate_pct / 100
    days = days_actual(start, end) if convention == "ACT/360" else days_30_360(start, end)
    answer = notional * rate * days / 360
    text = (
        f"A loan of notional {notional:,} accrues interest at an annual rate of "
        f"{rate_pct:.2f}% from {start.isoformat()} to {end.isoformat()} under the "
        f"{convention} day-count convention. What is the accrued interest? " + _INSTRUCTION
    )
    params = {
        "notional": notional,
        "rate": rate,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "convention": convention,
    }
    return RateQuestion(qid, "day_count_accrual", text, answer, params)


def _forward_rate(rng: random.Random, qid: str) -> RateQuestion:
    t1 = rng.randint(1, 4)
    t2 = t1 + rng.randint(1, 4)
    s1_pct = rng.randrange(100, 501) / 100
    s2_pct = s1_pct + rng.randrange(10, 151) / 100  # upward-sloping curve
    s1, s2 = s1_pct / 100, s2_pct / 100
    forward = ((1 + s2) ** t2 / (1 + s1) ** t1) ** (1 / (t2 - t1)) - 1
    answer = forward * 100  # answer expressed in percent
    text = (
        f"The {t1}-year spot rate is {s1_pct:.2f}% and the {t2}-year spot rate is "
        f"{s2_pct:.2f}%, both with annual compounding. What is the annualized forward "
        f"rate between year {t1} and year {t2}? Express your answer in percent "
        f"(e.g. 4.25 for 4.25%). " + _INSTRUCTION
    )
    params = {"t1": t1, "t2": t2, "s1": s1, "s2": s2}
    return RateQuestion(qid, "forward_rate", text, answer, params)


def _annuity_payment(rng: random.Random, qid: str) -> RateQuestion:
    principal = rng.randrange(50_000, 500_001, 10_000)
    rate_pct = rng.randrange(200, 701) / 100
    n_months = rng.choice([60, 120, 180, 240, 300, 360])
    r_m = rate_pct / 100 / 12
    answer = principal * r_m / (1 - (1 + r_m) ** (-n_months))
    text = (
        f"A fully amortizing loan of {principal:,} carries an annual nominal rate of "
        f"{rate_pct:.2f}% with monthly compounding, repaid over {n_months} equal monthly "
        f"payments. What is the monthly payment? " + _INSTRUCTION
    )
    params = {"principal": principal, "rate": rate_pct / 100, "n_months": n_months}
    return RateQuestion(qid, "annuity_payment", text, answer, params)


def _bond_price(rng: random.Random, qid: str) -> RateQuestion:
    face = 1000
    coupon_pct = rng.randrange(100, 801, 25) / 100
    yield_pct = rng.randrange(100, 801, 5) / 100
    n_years = rng.randint(2, 10)
    c, y = coupon_pct / 100, yield_pct / 100
    coupon = c * face
    answer = coupon * (1 - (1 + y) ** (-n_years)) / y + face * (1 + y) ** (-n_years)
    text = (
        f"A bond with face value {face:,} pays an annual coupon of {coupon_pct:.2f}% and "
        f"matures in {n_years} years. The yield to maturity is {yield_pct:.2f}% (annual "
        f"compounding). What is the bond's price? " + _INSTRUCTION
    )
    params = {"face": face, "coupon": c, "yield": y, "n_years": n_years}
    return RateQuestion(qid, "bond_price", text, answer, params)


_BUILDERS = {
    "simple_interest": _simple_interest,
    "compound_interest": _compound_interest,
    "day_count_accrual": _day_count_accrual,
    "forward_rate": _forward_rate,
    "annuity_payment": _annuity_payment,
    "bond_price": _bond_price,
}


def generate_questions(seed: int = 42) -> list[RateQuestion]:
    """Generate the deterministic 25-question rate-math set for ``seed``."""
    rng = random.Random(seed)
    questions: list[RateQuestion] = []
    i = 1
    for category, count in CATEGORY_COUNTS:
        builder = _BUILDERS[category]
        for _ in range(count):
            questions.append(builder(rng, f"rm-{i:03d}"))
            i += 1
    return questions
