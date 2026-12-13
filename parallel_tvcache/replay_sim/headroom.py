"""Parallelism headroom (plan item C3) and a re-batched counterfactual workload.

Harnesses such as OpenHands issue one tool call per step, so their traces have
no parallel turns. Consecutive calls that are all read-only (read/grep/find/ls,
or a read-only bash command) change no state, so a model *could* have issued
each such run as one parallel turn. :func:`headroom` measures how much of a
trace is like that; :func:`rebatch_readonly` rewrites the trace as if the model
had batched them, so the cache designs can be compared on a parallel workload
built from a stronger model's real calls.

The counterfactual is an upper bound on batching: in reality the model reads one
result before choosing the next call, so not every run would be batched.
"""

from __future__ import annotations

import collections
from typing import Any

from parallel_tvcache.replay_sim.commands import mutates


def _is_ro(r: dict[str, Any]) -> bool:
    return not mutates(r["tool"], r.get("args") or {}, "tool+bash")


def _trial_turns(calls: list[dict[str, Any]]) -> dict[tuple[str, str], list[list[dict]]]:
    by: dict[tuple[str, str], dict[int, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in calls:
        by[(r["task"], r["trial"])][r["turn"]].append(r)
    return {k: [sorted(v[t], key=lambda r: r["pos"]) for t in sorted(v)] for k, v in by.items()}


def _groups(turns: list[list[dict]]) -> list[list[list[dict]]]:
    """Consecutive all-read-only turns merge into one group; any other turn stands alone."""
    out: list[list[list[dict]]] = []
    prev_ro = False
    for t in turns:
        ro = bool(t) and all(_is_ro(r) for r in t)
        if ro and prev_ro:
            out[-1].append(t)
        else:
            out.append([t])
        prev_ro = ro
    return out


def headroom(calls: list[dict[str, Any]]) -> dict[str, Any]:
    trials = _trial_turns(calls)
    n_turns = n_after = calls_in_batches = 0
    fan = collections.Counter()
    for turns in trials.values():
        groups = _groups(turns)
        n_turns += len(turns)
        n_after += len(groups)
        for g in groups:
            k = sum(len(t) for t in g)
            fan[k] += 1
            if len(g) > 1:
                calls_in_batches += k
    multi_before = sum(1 for turns in trials.values() for t in turns if len(t) > 1)
    multi_after = sum(v for k, v in fan.items() if k > 1)
    tot = sum(fan.values())
    cdf, run = [], 0
    for k in sorted(fan):
        run += fan[k]
        cdf.append({"calls_per_turn": k, "turns": fan[k], "cdf": run / tot if tot else None})
    return {
        "tool_turns": n_turns,
        "tool_turns_if_batched": n_after,
        "turn_reduction": 1 - n_after / n_turns if n_turns else None,
        "calls": len(calls),
        "calls_in_batchable_runs": calls_in_batches,
        "fraction_calls_batchable": calls_in_batches / len(calls) if calls else None,
        "multi_call_turns_before": multi_before,
        "multi_call_turns_after": multi_after,
        "multi_call_fraction_after": multi_after / tot if tot else None,
        "fan_out_cdf_after": cdf,
    }


def rebatch_readonly(calls: list[dict[str, Any]], sessions: list[dict[str, Any]] | None = None):
    """Rewrite each trial so runs of read-only turns become one parallel turn.

    Timing: a merged turn starts after the first original turn's model gap; the
    generation time of the absorbed turns is dropped (the model would not have
    needed them); every call keeps its own latency and runs concurrently.
    Returns (calls, sessions) in the usual schema.
    """
    out: list[dict[str, Any]] = []
    dropped_llm: dict[tuple[str, str], float] = collections.defaultdict(float)
    dropped_turns: collections.Counter = collections.Counter()
    for (task, trial), turns in _trial_turns(calls).items():
        cursor = None
        prev_orig_end = None
        new_turn = 0
        for g in _groups(turns):
            first = g[0]
            starts = [r["start"] for r in first if r.get("start") is not None]
            orig_t0 = min(starts) if starts else (prev_orig_end or 0.0)
            gap = 0.0 if prev_orig_end is None else max(0.0, orig_t0 - prev_orig_end)
            t0 = orig_t0 if cursor is None else cursor + gap
            ends = []
            pos = 0
            for t in g:
                for r in t:
                    lat = float(r.get("latency") or 0.0)
                    nr = dict(r, turn=new_turn, pos=pos, start=t0, end=t0 + lat, turn_n_calls=sum(len(x) for x in g))
                    out.append(nr)
                    ends.append(t0 + lat)
                    pos += 1
            for t in g[1:]:
                dropped_llm[(task, trial)] += float(t[0].get("turn_llm_s") or 0.0)
                dropped_turns[(task, trial)] += 1
            last = g[-1]
            last_ends = [r["end"] for r in last if r.get("end") is not None]
            prev_orig_end = max(last_ends) if last_ends else orig_t0
            cursor = max(ends) if ends else t0
            new_turn += 1
    new_sessions = None
    if sessions is not None:
        new_sessions = []
        for s in sessions:
            k = (s["task"], s["trial"])
            new_sessions.append(dict(s, llm_s=max(0.0, (s.get("llm_s") or 0.0) - dropped_llm.get(k, 0.0)),
                                     n_turns=max(0, (s.get("n_turns") or 0) - dropped_turns.get(k, 0))))
    return out, new_sessions
