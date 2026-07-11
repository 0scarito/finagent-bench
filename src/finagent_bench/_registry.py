"""inspect_ai registry hook (entry point ``inspect_ai`` → this module).

Importing the tasks here registers them so the CLI can resolve
``inspect eval finagent_bench/rate_math`` after ``pip install``.
"""

from finagent_bench.tasks import financebench, rate_math

__all__ = ["financebench", "rate_math"]
