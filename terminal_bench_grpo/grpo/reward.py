"""Appendix C terminal-bench reward: -1, 0, or +1.

A rollout scores -1 when any tool call is malformed, 0 when the format is
valid but the task tests fail, and +1 when the format is valid and ``/test``
passes. veRL's naive reward manager calls :func:`compute_score` on the
decoded rollout, which carries a ``[[TB_REWARD:...]]`` mark written by the
agent loop after grading.
"""

from __future__ import annotations

import re
from typing import Optional

_MARK = re.compile(r"\[\[TB_REWARD:(-?\d+(?:\.\d+)?)\]\]")


def terminal_bench_reward(*, format_ok: bool, tests_passed: bool) -> float:
    """Map format and test outcome to the paper reward."""
    if not format_ok:
        return -1.0
    if tests_passed:
        return 1.0
    return 0.0


def format_reward_mark(reward: float) -> str:
    """Short suffix the veRL reward function reads back out of the rollout text."""
    return f"[[TB_REWARD:{reward:g}]]"


def parse_reward_mark(text: str) -> Optional[float]:
    """Return the marked reward, or None when the rollout was not graded."""
    match = _MARK.search(text or "")
    if match is None:
        return None
    return float(match.group(1))


def compute_score(
    data_source: str = "",
    solution_str: str = "",
    ground_truth: str = "",
    extra_info: Optional[dict] = None,
    **_kwargs,
) -> float:
    """veRL custom reward. Missing mark means the tool format was not graded."""
    del data_source, ground_truth, extra_info
    marked = parse_reward_mark(solution_str)
    if marked is None:
        return -1.0
    return marked
