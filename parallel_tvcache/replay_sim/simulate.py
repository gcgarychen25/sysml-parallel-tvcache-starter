"""Replay recorded tool calls through a TVCache configuration.

Model (mirrors tvclient + parallel_tvcache.cache.tool_gateway):

* **Key.** ``stateful``: path = (state-changing calls before this one) + (this
  call), as in tvclient ``lookup_or_execute``. Read-only calls are looked up
  against the chain but never extend it. ``stateless``: path = (this call) only
  (unsafe upper bound, used for the correctness comparison).
* **Order inside a parallel turn.** ``arrival``: each call extends the chain in
  emitted order, so siblings become each other's history (Exp B / Exp C).
  ``turn_set``: every call in a turn is keyed on the chain *before* the turn;
  the turn's state-changing calls are then appended in canonical (sorted) order.
* **Outcomes.** hit (entry ready before the call starts) · inflight (entry
  being produced by another call; wait for it — Design A WAIT) · miss.
* **Executor / replay debt.** A hit on a state-changing call does not mutate
  the rollout's sandbox. The next miss must first replay the skipped calls
  (tvclient ``suffix_calls``), unless a deeper snapshot exists, which costs a
  restore. Snapshots are taken by tvclient's adaptive policy: when executed time
  since the last snapshot exceeds ``snapshot_multiplier * fork_cost_s``.
* **Locks.** ``global`` = Exp B gateway (one lock for all RPCs). ``design_a`` =
  Exp C gateway (per-rollout lock for every call, plus a per-task lock for
  state-changing calls). ``none`` = proposed concurrent executor.
* **Timeline.** Request times come from the cache-OFF log. The cache does not
  feed back into later request times (a faster rollout would really issue its
  next calls earlier); this is the main approximation — validate with a live
  cache-ON run (``scripts/replay/check_vs_live.py``).
"""

from __future__ import annotations

import collections
import dataclasses
import heapq
import random
import zlib
from dataclasses import dataclass, field
from typing import Any

from parallel_tvcache.replay_sim.commands import call_key, mutates

OUTCOME_REUSE = ("hit", "inflight", "turn_hit", "turn_inflight")


@dataclass(frozen=True)
class SimConfig:
    name: str = "custom"
    cache: bool = True
    key_scope: str = "stateful"  # stateful | stateless
    mutate_classifier: str = "tool"  # tool | tool+bash | all
    order: str = "arrival"  # arrival | turn_set
    # Order in which a turn's concurrent calls reach the cache (matters for order="arrival").
    # emitted: model order · random: a race, shuffled per turn (seeded) · recorded: gateway arrival
    # from a cache-ON log (end - live elapsed), else start time.
    arrival: str = "emitted"
    seed: int = 0
    # closed: a trial's next turn starts when its previous turn ends in the simulation (default).
    # recorded: every call is issued at its recorded time (gateway arrival when known) — for
    # validating against a cache-ON log, where those times already include the cache's effect.
    timeline: str = "closed"
    # Every lookup misses (inserts, snapshots, locks and overhead still happen): the cache path's cost
    # without any reuse. Baseline for "saved vs same path" — the analogue of the live Table 2 metric.
    no_reuse: bool = False
    storage: str = "per_call"  # per_call | whole_turn | hybrid
    args_mode: str = "sorted"  # raw | sorted | normalized
    coalesce: str = "none"  # none | readonly | all
    locks: str = "none"  # none | design_a | global
    replay_debt: bool = True
    snapshot: str = "adaptive"  # none | adaptive | every
    fork_cost_s: float = 1.0
    restore_cost_s: float = 1.0
    snapshot_multiplier: float = 2.0
    initial_fork_estimate_s: float = 1.0  # tvclient INITIAL_FORK_COST_SECONDS: threshold until a task's first fork is measured
    lookup_s: float = 0.002
    insert_s: float = 0.005
    exec_overhead_s: float = 0.0  # extra cost of executing through the cache path (RPC + docker exec)
    latency_scale: float = 1.0
    schedule: str = "concurrent"  # concurrent | sequential
    cache_errors: bool = False  # tvclient never caches "Failed to execute" results

    def with_(self, **kw: Any) -> "SimConfig":
        return dataclasses.replace(self, **kw)


PRESETS: dict[str, SimConfig] = {
    "none": SimConfig(name="none", cache=False),
    # Exp B: stock tvclient path, global gateway lock, arrival order.
    "tvcache_seq": SimConfig(name="tvcache_seq", order="arrival", arrival="random", coalesce="none", locks="global"),
    # Exp C Design A: same keys, WAIT on in-flight read-only keys, per-rollout + per-task(mutating) locks.
    "design_a": SimConfig(name="design_a", order="arrival", arrival="random", coalesce="readonly", locks="design_a"),
    # Proposed parallel-aware design: turn-set keys, hybrid storage, coalescing, no gateway serialization.
    "parallel": SimConfig(
        name="parallel", order="turn_set", storage="hybrid", coalesce="all", locks="none", args_mode="normalized"
    ),
    # Proposed + read-only bash classifier (cat/ls/grep/git status don't extend the chain).
    "parallel_bashro": SimConfig(
        name="parallel_bashro",
        order="turn_set",
        storage="hybrid",
        coalesce="all",
        locks="none",
        args_mode="normalized",
        mutate_classifier="tool+bash",
    ),
    # Unsafe upper bound: key = call only (ignores sandbox state). Correctness comparison only.
    "stateless": SimConfig(
        name="stateless", key_scope="stateless", coalesce="all", locks="none", replay_debt=False, snapshot="none"
    ),
}

# Cost profiles fitted to live gateway timings (see docs/replay_simulator.md, "Calibration").
PROFILES: dict[str, dict[str, float]] = {
    # TMax-8 Exp B/C on Mac Docker Desktop: per-call docker-exec/RPC overhead ~0.25-0.35 s,
    # docker commit (snapshot) and restore ~20 s each. Fit: median, mean, p90 and total gateway time.
    "tmax8-mac": {"exec_overhead_s": 0.3, "fork_cost_s": 20.0, "restore_cost_s": 20.0},
    "default": {},
}

DEFAULT_PRESETS = ("none", "tvcache_seq", "design_a", "parallel", "parallel_bashro", "stateless")


# --------------------------------------------------------------------- timeline


@dataclass
class _CallEv:
    row: dict[str, Any]
    offset: float  # dispatch offset from the turn's first call
    lat: float
    key: str
    mut: bool
    req: float = 0.0


@dataclass
class _TurnEv:
    task: str
    trial: str
    turn: int
    gap: float  # recorded idle time before this turn (model generation); first turn: 0
    calls: list[_CallEv]
    t0: float = 0.0


@dataclass
class _Trial:
    task: str
    trial: str
    start: float
    turns: list[_TurnEv]


def build_trials(calls: list[dict[str, Any]], cfg: SimConfig) -> dict[str, list[_Trial]]:
    """Group calls into trials and turns with the recorded gaps between turns.

    Replay is closed-loop: a trial's next turn starts ``gap`` seconds after its
    previous turn finished *in the simulation*, so a cache that speeds up (or
    slows down) a rollout shifts its later requests. With the cache off and
    ``latency_scale=1`` this reproduces the recorded timeline exactly.
    """
    by_trial: dict[tuple[str, str], dict[int, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in calls:
        by_trial[(r["task"], r["trial"])][r["turn"]].append(r)
    out: dict[str, list[_Trial]] = collections.defaultdict(list)
    for (task, trial), turns in by_trial.items():
        starts_all = [c["start"] for t in turns.values() for c in t if c.get("start") is not None]
        trial_t0 = min(starts_all) if starts_all else 0.0
        prev_end = trial_t0
        evs: list[_TurnEv] = []
        for turn_idx in sorted(turns):
            rows = sorted(turns[turn_idx], key=lambda r: r["pos"])
            starts = [r["start"] for r in rows if r.get("start") is not None]
            orig_t0 = min(starts) if starts else prev_end
            gap = max(0.0, orig_t0 - prev_end)
            cevs = []
            for r in rows:
                tool, args = r["tool"], r.get("args") or {}
                cevs.append(
                    _CallEv(
                        row=r,
                        offset=max(0.0, (r["start"] - orig_t0)) if r.get("start") is not None else 0.0,
                        lat=float(r.get("latency") or 0.0) * cfg.latency_scale,
                        key=call_key(tool, args, cfg.args_mode),
                        mut=(cfg.key_scope == "stateful" and mutates(tool, args, cfg.mutate_classifier)),
                    )
                )
            cevs = _arrival_order(cevs, cfg, task, trial, turn_idx)
            ends = [r["end"] for r in rows if r.get("end") is not None]
            prev_end = max(ends) if ends else orig_t0
            evs.append(_TurnEv(task=task, trial=trial, turn=turn_idx, gap=gap, calls=cevs))
        out[task].append(_Trial(task=task, trial=trial, start=trial_t0, turns=evs))
    for task in out:
        out[task].sort(key=lambda t: (t.start, t.trial))
    return out


def _recorded_arrival(c: _CallEv) -> float:
    r = c.row
    if r.get("end") is not None and isinstance(r.get("live_elapsed"), (int, float)):
        return r["end"] - r["live_elapsed"]
    return r.get("start") or 0.0


def _arrival_order(cevs: list[_CallEv], cfg: SimConfig, task: str, trial: str, turn: int) -> list[_CallEv]:
    if len(cevs) < 2 or cfg.arrival == "emitted":
        return cevs
    if cfg.arrival == "random":
        rng = random.Random(zlib.crc32(f"{cfg.seed}|{task}|{trial}|{turn}".encode()))
        out = list(cevs)
        rng.shuffle(out)
        return out
    if cfg.arrival == "recorded":
        return sorted(cevs, key=lambda c: (_recorded_arrival(c), c.row["pos"]))
    raise ValueError(f"unknown arrival {cfg.arrival!r}")


# ---------------------------------------------------------------- simulation


@dataclass
class _Entry:
    ready: float
    trial: str
    turn: int
    snapshot_ready: float | None = None


@dataclass
class _Rollout:
    chain: list[str] = field(default_factory=list)
    chain_lat: list[float] = field(default_factory=list)
    applied: set[int] = field(default_factory=set)
    unsnap: float = 0.0
    pending_snap: float | None = None  # turn_set: snapshot taken mid-turn, registered at turn end
    fork_est: float | None = None  # this rollout's fork-cost estimate (tvclient fetches it at its first miss)


@dataclass
class SimResult:
    config: SimConfig
    calls: list[dict[str, Any]]
    turns: list[dict[str, Any]]


def _contig(applied: set[int]) -> int:
    d = 0
    while d in applied:
        d += 1
    return d


def simulate(calls: list[dict[str, Any]], cfg: SimConfig) -> SimResult:
    out_calls: list[dict[str, Any]] = []
    out_turns: list[dict[str, Any]] = []
    for task, trials in build_trials(calls, cfg).items():
        _simulate_task(task, trials, cfg, out_calls, out_turns)
    return SimResult(config=cfg, calls=out_calls, turns=out_turns)


def _simulate_task(task: str, trials: list[_Trial], cfg: SimConfig, out_calls, out_turns) -> None:
    """Event loop over one task's trials (they share one cache, like Harbor pass@k)."""
    if not trials:
        return
    state = _TaskState()
    heap: list[tuple[float, int, int, int]] = []  # (t0, seq, trial_idx, turn_idx)
    seq = 0
    first = trials[:1] if cfg.schedule == "sequential" else trials
    for i, tr in enumerate(first):
        if tr.turns:
            heapq.heappush(heap, (tr.start, seq, i, 0))
            seq += 1
    if cfg.timeline == "recorded":
        evs = []
        for tr in trials:
            for tv in tr.turns:
                for c in tv.calls:
                    c.req = _recorded_arrival(c)
                tv.t0 = min((c.req for c in tv.calls), default=0.0)
                if cfg.arrival == "recorded":
                    tv.calls.sort(key=lambda c: (c.req, c.row["pos"]))
                else:  # concurrent dispatch at the turn's first arrival, order per cfg.arrival
                    for c in tv.calls:
                        c.req = tv.t0
                evs.append(tv)
        for tv in sorted(evs, key=lambda t: (t.t0, t.trial, t.turn)):
            _simulate_turn(task, tv, cfg, state, out_calls, out_turns)
        return
    while heap:
        t0, _, ti, ki = heapq.heappop(heap)
        tv = trials[ti].turns[ki]
        tv.t0 = t0
        for c in tv.calls:
            c.req = t0 + c.offset
        wait = _simulate_turn(task, tv, cfg, state, out_calls, out_turns)
        finish = t0 + wait
        seq += 1
        if ki + 1 < len(trials[ti].turns):
            heapq.heappush(heap, (finish + trials[ti].turns[ki + 1].gap, seq, ti, ki + 1))
        elif cfg.schedule == "sequential" and ti + 1 < len(trials):
            heapq.heappush(heap, (finish, seq, ti + 1, 0))


@dataclass
class _TaskState:
    cache: dict[tuple, _Entry] = field(default_factory=dict)
    snapshots: dict[tuple, float] = field(default_factory=dict)
    turn_cache: dict[tuple, _Entry] = field(default_factory=dict)
    rollouts: dict[str, _Rollout] = field(default_factory=lambda: collections.defaultdict(_Rollout))
    lock_free: dict[str, float] = field(default_factory=lambda: collections.defaultdict(float))
    forks_seen: bool = False


def _simulate_turn(task: str, tv: _TurnEv, cfg: SimConfig, S: _TaskState, out_calls, out_turns) -> float:
    """Simulate one turn, append its rows, return its tool wait (slowest call)."""
    stateful = cfg.key_scope == "stateful"
    wait_none = max((c.offset + c.lat for c in tv.calls), default=0.0)
    passed = tv.calls[0].row.get("passed") if tv.calls else None
    if not cfg.cache:
        recs = [_call_row(task, tv, c, "none", c.req, c.req + c.lat, c.lat) for c in tv.calls]
        out_calls.extend(recs)
        out_turns.append(_turn_row(task, tv, wait_none, wait_none, recs, passed, cfg))
        return wait_none

    st = S.rollouts[tv.trial]
    prefix0 = tuple(st.chain) if stateful else ()
    records: list[dict[str, Any]] = []
    tkey = (prefix0, frozenset(c.key for c in tv.calls))

    # ---- whole-turn lookup (whole_turn / hybrid): order-insensitive set key
    if cfg.storage in ("whole_turn", "hybrid"):
        e = None if cfg.no_reuse else S.turn_cache.get(tkey)
        kind = None
        if e is not None and e.ready <= tv.t0:
            kind, fin = "turn_hit", tv.t0 + cfg.lookup_s
        elif e is not None and cfg.coalesce == "all":
            kind, fin = "turn_inflight", e.ready + cfg.lookup_s
        if kind:
            for c in tv.calls:
                rec = _call_row(task, tv, c, kind, tv.t0, fin, fin - tv.t0)
                rec.update(source_trial=e.trial, source_turn=e.turn)
                records.append(rec)
            _extend_chain_after_turn(st, tv, cfg, executed=set())
            out_calls.extend(records)
            wait = fin - tv.t0
            out_turns.append(_turn_row(task, tv, wait_none, wait, records, passed, cfg))
            return wait
    force_miss = cfg.storage == "whole_turn"
    turn_lookup_s = cfg.lookup_s if cfg.storage in ("whole_turn", "hybrid") else 0.0

    executed_mut: set[str] = set()
    for c in tv.calls:
        prefix = (tuple(st.chain) if cfg.order == "arrival" else prefix0) if stateful else ()
        path = prefix + (c.key,)
        if cfg.locks == "global":
            locks = ["global"]
        elif cfg.locks == "design_a":
            locks = ["task", f"rollout:{tv.trial}"] if c.mut else [f"rollout:{tv.trial}"]
        else:
            locks = []
        ready_at = c.req + turn_lookup_s
        start = max([ready_at] + [S.lock_free[l] for l in locks])
        lock_wait = start - ready_at
        e = None if (force_miss or cfg.no_reuse) else S.cache.get(path)
        replay_s, restored, forked = 0.0, 0, 0
        if e is not None and e.ready <= start:
            outcome, cost = "hit", cfg.lookup_s
        elif e is not None and (cfg.coalesce == "all" or (cfg.coalesce == "readonly" and not c.mut)):
            outcome, cost = "inflight", cfg.lookup_s + (e.ready - start)
        else:
            outcome = "miss"
            cost = 0.0 if force_miss else cfg.lookup_s
            if st.fork_est is None and cfg.snapshot == "adaptive":
                st.fork_est = cfg.fork_cost_s if S.forks_seen else cfg.initial_fork_estimate_s
            if stateful and cfg.replay_debt:
                # tvclient _acquire_environment: resume from the live sandbox or a deeper snapshot,
                # then replay the state-changing calls this rollout skipped via hits.
                L = len(prefix)
                live = _contig(st.applied)
                snap_depth = 0
                if cfg.snapshot != "none":
                    for d in range(L, live, -1):
                        ready = S.snapshots.get(tuple(st.chain[:d]))
                        if ready is not None and ready <= start + cost:
                            snap_depth = d
                            break
                if snap_depth > live:
                    cost += cfg.restore_cost_s
                    st.applied = set(range(snap_depth))
                    st.unsnap = 0.0
                    restored = 1
                for i in range(L):
                    if i not in st.applied:
                        lat_i = st.chain_lat[i]
                        cost += lat_i + cfg.exec_overhead_s
                        replay_s += lat_i
                        st.applied.add(i)
                        st.unsnap += lat_i + cfg.exec_overhead_s
                        if _should_snapshot(st, cfg, S):
                            cost += cfg.fork_cost_s
                            forked += 1
                            S.forks_seen = True
                            st.fork_est = cfg.fork_cost_s
                            S.snapshots.setdefault(tuple(st.chain[: i + 1]), start + cost)
                            st.unsnap = 0.0
                cost += c.lat + cfg.exec_overhead_s
                if c.mut:
                    st.unsnap += c.lat + cfg.exec_overhead_s
                    executed_mut.add(c.key)
                    if cfg.order == "arrival":
                        st.applied.add(len(st.chain))  # the index this call takes below
                    if _should_snapshot(st, cfg, S):
                        cost += cfg.fork_cost_s
                        forked += 1
                        S.forks_seen = True
                        st.fork_est = cfg.fork_cost_s
                        st.unsnap = 0.0
                        if cfg.order == "arrival":
                            S.snapshots.setdefault(tuple(st.chain) + (c.key,), start + cost)
                        elif st.pending_snap is None:
                            st.pending_snap = start + cost
            else:
                cost += c.lat + cfg.exec_overhead_s
            cost += cfg.insert_s
            if cfg.cache_errors or not c.row.get("is_error"):
                old = S.cache.get(path)
                fin_new = start + cost
                if old is None or old.ready > fin_new:
                    S.cache[path] = _Entry(ready=fin_new, trial=tv.trial, turn=tv.turn)
        fin = start + cost
        if outcome != "inflight":  # Design A followers wait on a future, not on the lock
            for l in locks:
                S.lock_free[l] = fin
        rec = _call_row(task, tv, c, outcome, start, fin, fin - c.req)
        rec.update(lock_wait=lock_wait, replay_s=replay_s, restored=restored, forked=forked)
        if outcome in ("hit", "inflight") and e is not None:
            rec.update(source_trial=e.trial, source_turn=e.turn)
        records.append(rec)
        if stateful and c.mut and cfg.order == "arrival":
            st.chain.append(c.key)
            st.chain_lat.append(c.lat)

    if cfg.order == "turn_set":
        _extend_chain_after_turn(st, tv, cfg, executed=executed_mut, snapshots=S.snapshots)
    wait = max((r["finish"] for r in records), default=tv.t0) - tv.t0
    if cfg.storage in ("whole_turn", "hybrid") and all(cfg.cache_errors or not c.row.get("is_error") for c in tv.calls):
        old = S.turn_cache.get(tkey)
        if old is None or old.ready > tv.t0 + wait:
            S.turn_cache[tkey] = _Entry(ready=tv.t0 + wait, trial=tv.trial, turn=tv.turn)
    out_calls.extend(records)
    out_turns.append(_turn_row(task, tv, wait_none, wait, records, passed, cfg))
    return wait


def _should_snapshot(st: _Rollout, cfg: SimConfig, S: "_TaskState") -> bool:
    """tvclient SnapshotPolicy: un-snapshotted runtime > multiplier x fork-cost estimate.

    The estimate is the server-side EMA per task: the 1 s seed until the task's first fork, then the
    measured cost (here ``fork_cost_s``)."""
    if cfg.snapshot == "every":
        return True
    if cfg.snapshot == "adaptive":
        if st.fork_est is None:  # lazily primed: the task's measured cost if any fork was reported yet
            st.fork_est = cfg.fork_cost_s if S.forks_seen else cfg.initial_fork_estimate_s
        return st.unsnap > cfg.snapshot_multiplier * st.fork_est
    return False


def _extend_chain_after_turn(st: _Rollout, tv: _TurnEv, cfg: SimConfig, executed: set[str], snapshots=None) -> None:
    """Append state-changing calls of a turn to the chain.

    turn_set: canonical sorted order; arrival (only reached for whole-turn hits):
    emitted order. Calls executed in this turn are marked applied to the sandbox.
    """
    if cfg.key_scope != "stateful":
        return
    muts = [(c.key, c.lat) for c in tv.calls if c.mut]
    if cfg.order == "turn_set":
        muts.sort()
    for k, lat in muts:
        idx = len(st.chain)
        st.chain.append(k)
        st.chain_lat.append(lat)
        if k in executed:
            st.applied.add(idx)
    pending, st.pending_snap = st.pending_snap, None
    if pending is not None and snapshots is not None:
        d = _contig(st.applied)
        if d:
            snapshots.setdefault(tuple(st.chain[:d]), pending)


def _call_row(task, tv: _TurnEv, c: _CallEv, outcome, start, fin, cost) -> dict[str, Any]:
    r = c.row
    return {
        "task": task,
        "trial": tv.trial,
        "turn": tv.turn,
        "pos": r["pos"],
        "tool": r["tool"],
        "cmd_class": r.get("cmd_class"),
        "phase": r.get("phase"),
        "mut": c.mut,
        "key": c.key,
        "outcome": outcome,
        "req": c.req,
        "start": start,
        "finish": fin,
        "cost": cost,
        "lat_none": c.lat,
        "is_error": bool(r.get("is_error")),
        "passed": r.get("passed"),
        "lock_wait": 0.0,
        "replay_s": 0.0,
        "restored": 0,
        "forked": 0,
        "source_trial": None,
        "source_turn": None,
    }


def _turn_row(task, tv: _TurnEv, wait_none, wait, records, passed, cfg: SimConfig) -> dict[str, Any]:
    outcomes = collections.Counter(r["outcome"] for r in records)
    n = len(tv.calls)
    n_reuse = sum(v for k, v in outcomes.items() if k in OUTCOME_REUSE)
    missed = [r for r in records if r["outcome"] == "miss"]
    return {
        "task": task,
        "trial": tv.trial,
        "turn": tv.turn,
        "t0": tv.t0,
        "n_calls": n,
        "wait_none": wait_none,
        "wait": wait,
        "n_reuse": n_reuse,
        "full_reuse": n > 0 and n_reuse == n,
        "partial_reuse": 0 < n_reuse < n,
        "slowest_miss_lat": max((r["lat_none"] for r in missed), default=0.0),
        "replay_s": sum(r["replay_s"] for r in records),
        "lock_wait_s": sum(r["lock_wait"] for r in records),
        "outcomes": dict(outcomes),
        "passed": passed,
    }
