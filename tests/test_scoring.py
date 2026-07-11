"""Unit tests for numeric extraction and tolerance matching (no inspect runtime)."""

import pytest

from finagent_bench.scoring import extract_last_number, extract_numbers, numbers_match


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The monthly payment is $1,234.56.", 1234.56),
        ("Interest ≈ 4.25% which is 0.0425 in decimal", 0.0425),  # last number wins
        ("FV = 10000 * 1.05^3 = 11576.25", 11576.25),
        ("about -3.2e-2 overall", -0.032),
        ("1,000,000", 1_000_000.0),
        ("Answer: 42", 42.0),
        ("no digits here at all", None),
        ("", None),
    ],
)
def test_extract_last_number(text, expected):
    assert extract_last_number(text) == expected


def test_extract_numbers_returns_all_in_order():
    assert extract_numbers("Spots are 3.00% and 4.50%; forward is 6.02%.") == [3.0, 4.5, 6.02]


def test_numbers_match_within_relative_tolerance():
    assert numbers_match(100.05, 100.0, rel_tol=1e-3)
    assert not numbers_match(101.0, 100.0, rel_tol=1e-3)


def test_numbers_match_near_zero_uses_absolute_guard():
    assert numbers_match(0.0, 1e-12, rel_tol=1e-3)
    assert not numbers_match(0.5, 0.0, rel_tol=1e-3)


def test_numbers_match_sign_sensitive():
    assert not numbers_match(-100.0, 100.0, rel_tol=1e-3)
