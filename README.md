# finagent-bench

An [inspect_ai](https://inspect.aisi.org.uk/) evaluation harness for finance tasks: a
self-contained, exact-answer **rate-math** benchmark (25 seeded questions with verifiable
closed-form answers) plus the open **FinanceBench** QA sample (150 questions over 10-K/10-Q
evidence excerpts). Built to answer one question: *can your model actually do fixed-income
arithmetic and read a filing?*

## Demo

A real run of the full rate-math task against inspect's mock model (proves the plumbing —
scoring, logging, metrics — with zero API keys):

```
$ inspect eval finagent_bench/rate_math --model mockllm/model

rate_math (25 samples): mockllm/model
dataset: rate_math

total time:            0:00:01
mockllm/model          3,266 tokens [I: 2,441, O: 825]
numeric_match
accuracy       0.000
stderr         0.000
```

Sample generated question (seed 42, `rm-014`, category `forward_rate`):

> The 3-year spot rate is 4.60% and the 5-year spot rate is 4.87%, both with annual
> compounding. What is the annualized forward rate between year 3 and year 5? Express your
> answer in percent (e.g. 4.25 for 4.25%). Respond with the numeric answer only, no units
> and no symbols.
>
> target: `5.276307325864371`

## What it does

**Task 1 — `rate_math` (flagship, fully self-contained).** A seeded generator produces 25
exact-answer questions across six categories:

| Category | Count | What it tests |
|---|---|---|
| `simple_interest` | 4 | I = P·r·t |
| `compound_interest` | 4 | FV = P·(1 + r/m)^(m·t), m ∈ {1, 2, 4, 12} |
| `day_count_accrual` | 5 | accrued interest under ACT/360 vs 30/360 (US bond basis) |
| `forward_rate` | 4 | implied forward from two spot rates, annual compounding |
| `annuity_payment` | 4 | fully amortizing monthly payment |
| `bond_price` | 4 | price from yield, annual coupons |

Every question carries its parameters in sample metadata, so answers are independently
recomputable (the test suite does exactly that, with re-derived formulas). Scoring extracts
the **last number** in the completion and compares at relative tolerance `1e-3`.

**Task 2 — `financebench`.** Loads the open-source slice of
[PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench)
(150 QA pairs over SEC-filing evidence excerpts) from HuggingFace. The prompt gives the model
the evidence text plus the question. Default scorer is a rough inclusion heuristic
(gold-number match at 1% tolerance, substring fallback); pass a `grader` model for proper
model-graded QA.

## Leaderboard

| Model | rate_math (25) | financebench (10-sample smoke) |
|---|---|---|
| `mockllm/model` (plumbing check) | 0.000 | 0.000 |

The mock model returns a canned string, so 0.000 is the expected result — the row exists to
show the harness runs end-to-end and produces scored logs. **Real model rows pending API
keys.** To contribute a row, run the commands below with a real provider.

## Install

```bash
git clone https://github.com/0scarito/finagent-bench
cd finagent-bench
pip install -e .
```

Python ≥ 3.10. Pulls in `inspect-ai` and `datasets`.

## Usage

Tasks are registered with inspect's CLI via an entry point, so after install:

```bash
# no API key needed — mock model proves the harness works
inspect eval finagent_bench/rate_math --model mockllm/model

# real providers: set the key, pick a model
ANTHROPIC_API_KEY=... inspect eval finagent_bench/rate_math --model anthropic/claude-sonnet-4-5
OPENAI_API_KEY=...    inspect eval finagent_bench/rate_math --model openai/gpt-5

# subset selection
inspect eval finagent_bench/rate_math --model mockllm/model --limit 5

# FinanceBench (downloads ~150 QA pairs from HuggingFace on first run)
inspect eval finagent_bench/financebench --model mockllm/model --limit 10

# FinanceBench with model-graded scoring instead of the inclusion heuristic
ANTHROPIC_API_KEY=... inspect eval finagent_bench/financebench \
  --model anthropic/claude-sonnet-4-5 -T grader=anthropic/claude-sonnet-4-5

# reproducibility knobs
inspect eval finagent_bench/rate_math --model mockllm/model -T seed=7 -T rel_tol=1e-3
```

Programmatic use:

```python
from inspect_ai import eval
from finagent_bench import rate_math

logs = eval(rate_math(limit=5), model="mockllm/model")
print(logs[0].results.scores[0].metrics["accuracy"].value)
```

API keys are read from environment variables only (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
etc., per inspect_ai's provider conventions). Nothing is stored in this repo.

## How it works

- **Generator** (`ratemath.py`): one `random.Random(seed)` instance drives all draws, so a
  seed fully determines the 25 questions. Parameters are drawn from integer grids and
  formatted from the same values used to compute answers — no float/text drift.
- **Day counts**: ACT/360 uses actual calendar days; 30/360 implements the US bond-basis
  adjustments (d1 31→30; d2 31→30 when d1 is 30).
- **Scoring** (`scoring.py`): a regex extracts numeric literals (thousands separators,
  scientific notation); the last one is compared with `math.isclose(rel_tol=1e-3,
  abs_tol=1e-9)`. "Last number wins" matches the prompt instruction to end with the final
  answer.
- **FinanceBench conversion** (`financebench.py`): each record becomes an inspect `Sample`
  with evidence + question as input and the gold answer as target; the record→sample function
  is pure and tested offline against a fake record.

References for the math: standard fixed-income identities — see e.g. Fabozzi, *The Handbook
of Fixed Income Securities*; day-count conventions per ISDA 2006 definitions (30/360 US).

## Tests

```bash
pip install -e ".[dev]"
pytest -q          # 22 pass, network tests deselected by default
pytest -q -m network   # +1: real HuggingFace download of FinanceBench
ruff check .
```

The suite verifies generator determinism, recomputes every answer with independently written
formulas (three seeds, 75 questions), unit-tests the number extraction, and runs two real
end-to-end evals with `mockllm/model` — including one that feeds the exact answers through
mock custom outputs and asserts accuracy 1.0.

## Limitations

Honest list:

- **No real-model results yet.** The leaderboard has only the mock plumbing row; nothing here
  says anything about actual model capability until API keys produce real rows.
- **rate_math is narrow.** 25 questions, six formula families, annual-coupon bonds only, no
  semi-annual bond math, no ACT/365 or ACT/ACT, no curve interpolation, no options/duration.
  It measures arithmetic reliability, not finance reasoning breadth.
- **Last-number extraction is a heuristic.** A model that answers correctly but appends a
  postscript containing another number gets marked wrong; a model told to answer in percent
  that answers in decimal is marked wrong (deliberately — units are part of the task).
- **The FinanceBench default scorer is noisy.** Number-inclusion at 1% tolerance will produce
  false positives (matching an incidental number) and false negatives (gold answers phrased
  qualitatively). Treat heuristic-scored FinanceBench accuracy as indicative only; use
  `-T grader=<model>` for anything you intend to cite.
- **FinanceBench here is the evidence-provided ("oracle") setting** — the retrieval part of
  the original benchmark (finding the evidence in a full filing) is not evaluated.
- **Tolerance choices are opinionated.** `rel_tol=1e-3` forgives rounding to ~3-4 significant
  figures; tighten with `-T rel_tol=...` if you want stricter grading.

## References

- Islam, P. et al. (2023). *FinanceBench: A New Benchmark for Financial Question Answering.*
  arXiv:2311.11944. Dataset: `PatronusAI/financebench` (open 150-question sample).
- UK AI Safety Institute. *Inspect: An open-source framework for large language model
  evaluations.* https://inspect.aisi.org.uk/
- ISDA (2006). *2006 ISDA Definitions* — day-count fraction conventions.

## License

MIT
