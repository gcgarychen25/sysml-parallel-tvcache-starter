"""Latency-regime diagnostic (plan item N6).

Explains why a cache with a ~10% hit rate saves almost no tool-wait on short
tasks: reused calls are cheap, every call through the cache path pays overhead,
and tool time is a small share of wall-clock time. Then shows where the same
design does pay off, by scaling latencies and by placing workloads on a map.

Break-even (call level). With n calls, count hit rate h, time-weighted hit rate
H, mean no-cache latency L, per-call cache-path overhead o and per-hit cost c::

    saved fraction  ~  H - (o + h*c) / L          -> positive iff  L > (o + h*c) / H

The simulator gives the exact number (slowest call per turn, replay debt,
snapshots, locks); the formula is the intuition and a sanity check.
"""

from __future__ import annotations

import collections
import statistics
from typing import Any, Iterable

from parallel_tvcache.replay_sim.calls import MISS_SOURCES, REUSE_SOURCES
from parallel_tvcache.replay_sim.metrics import summarize
from parallel_tvcache.replay_sim.simulate import OUTCOME_REUSE, PRESETS, SimConfig, simulate


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _q(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


# ------------------------------------------------------------ 1. who hits, how slow


def class_breakdown(sim_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per command class: calls, reuse rate, median latency, share of tool time."""
    total_lat = sum(c["lat_none"] for c in sim_calls) or 1.0
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for c in sim_calls:
        groups[c.get("cmd_class") or "other"].append(c)
    rows = []
    for cls, cs in sorted(groups.items(), key=lambda kv: -sum(c["lat_none"] for c in kv[1])):
        reused = [c for c in cs if c["outcome"] in OUTCOME_REUSE]
        lat = [c["lat_none"] for c in cs]
        rows.append(
            {
                "cmd_class": cls,
                "calls": len(cs),
                "reused": len(reused),
                "hit_rate": len(reused) / len(cs),
                "median_latency_s": _median(lat),
                "p90_latency_s": _q(lat, 0.9),
                "share_of_tool_time": sum(lat) / total_lat,
                "share_of_saved_time_ceiling": sum(c["lat_none"] for c in reused) / total_lat,
            }
        )
    return rows


def latency_split(sim_calls: list[dict[str, Any]]) -> dict[str, Any]:
    reused = [c["lat_none"] for c in sim_calls if c["outcome"] in OUTCOME_REUSE]
    allv = [c["lat_none"] for c in sim_calls]
    return {
        "all": {"n": len(allv), "median_s": _median(allv), "mean_s": (sum(allv) / len(allv)) if allv else None},
        "reused": {"n": len(reused), "median_s": _median(reused), "mean_s": (sum(reused) / len(reused)) if reused else None},
        "all_values": sorted(allv),
        "reused_values": sorted(reused),
    }


# ------------------------------------------------------------ 3. cache-path overhead


def estimate_overhead(none_calls: list[dict[str, Any]], cache_calls: list[dict[str, Any]]) -> dict[str, Any]:
    """o = median(miss latency through the cache) - median(latency without cache), per class.

    ``none_calls``: extracted from the cache-OFF run. ``cache_calls``: extracted
    from a cache-ON run of the same tasks (Exp B/C), using the observed latency
    of its misses. Also reports c = median observed latency of live hits.
    """
    none_by = collections.defaultdict(list)
    for r in none_calls:
        if r.get("latency_observed") is not None:
            none_by[r["cmd_class"]].append(r["latency_observed"])
    miss_by = collections.defaultdict(list)
    hits = []
    for r in cache_calls:
        lat = r.get("latency_observed")
        if lat is None:
            continue
        if r.get("live_source") in MISS_SOURCES:
            miss_by[r["cmd_class"]].append(lat)
        elif r.get("live_source") in REUSE_SOURCES:
            hits.append(lat)
    per_class = []
    num = den = 0.0
    for cls in sorted(set(none_by) & set(miss_by)):
        a, b = _median(miss_by[cls]), _median(none_by[cls])
        o = a - b
        per_class.append({"cmd_class": cls, "n_cache_miss": len(miss_by[cls]), "n_none": len(none_by[cls]),
                          "median_cache_miss_s": a, "median_none_s": b, "overhead_s": o})
        num += o * len(miss_by[cls])
        den += len(miss_by[cls])
    # Robust overall estimate: median of all cache-ON misses minus median of all cache-OFF calls.
    # (A count-weighted mean of per-class differences is dominated by classes whose misses include
    # snapshots and lock queueing.)
    all_miss = [x for v in miss_by.values() for x in v]
    all_none = [x for v in none_by.values() for x in v]
    robust = (_median(all_miss) - _median(all_none)) if all_miss and all_none else None
    return {
        "per_class": per_class,
        "overhead_s": robust,
        "overhead_weighted_mean_s": (num / den) if den else None,
        "hit_cost_s": _median(hits),
        "n_live_hits": len(hits),
    }


# ------------------------------------------------------------ 4. tool share of wall


def tool_share(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    shares = []
    tool = llm = 0.0
    for s in sessions:
        t, l = s.get("tool_wait_s") or 0.0, s.get("llm_s") or 0.0
        tool += t
        llm += l
        if t + l > 0:
            shares.append(t / (t + l))
    return {
        "sessions": len(sessions),
        "tool_wait_s": tool,
        "llm_s": llm,
        "aggregate_tool_share": tool / (tool + llm) if tool + llm else None,
        "median_session_tool_share": _median(shares),
    }


# ------------------------------------------------------------ 5. break-even


def break_even(summary: dict[str, Any], overhead_s: float, hit_cost_s: float) -> dict[str, Any]:
    h = summary.get("per_call_hit_rate") or 0.0
    H = summary.get("time_weighted_hit_rate") or 0.0
    L = summary.get("mean_call_latency_none_s") or 0.0
    predicted = (H - (overhead_s + h * hit_cost_s) / L) if L > 0 else None
    L_star = ((overhead_s + h * hit_cost_s) / H) if H > 0 else None
    return {
        "h": h,
        "H": H,
        "mean_latency_s": L,
        "overhead_s": overhead_s,
        "hit_cost_s": hit_cost_s,
        "predicted_saved_rate": predicted,
        "simulated_saved_rate": summary.get("tool_wait_saved_rate"),
        "break_even_mean_latency_s": L_star,
        "regime": None if L_star is None else ("profitable" if L > L_star else "overhead-dominated"),
    }


def cost_accounting(sim_calls: list[dict[str, Any]], cfg: SimConfig) -> dict[str, Any]:
    """Call-level ledger of where cache time goes (sums over calls, not per-turn maxima).

    avoided      tool time not executed thanks to reuse (no-cache latency of reused calls)
    inflight     time reused calls still waited for another rollout's execution
    lock_wait    time calls queued on gateway locks
    replay       re-executing state-changing calls a rollout skipped via hits
    snapshots    docker-commit style forks (count x fork cost)
    restores     snapshot restores (count x restore cost)
    path_cost    lookups/inserts + per-executed-call overhead o
    """
    reused = [c for c in sim_calls if c["outcome"] in OUTCOME_REUSE]
    executed = [c for c in sim_calls if c["outcome"] == "miss"]
    inflight = sum(max(0.0, c["finish"] - c["start"] - cfg.lookup_s) for c in reused if "inflight" in c["outcome"])
    forks = sum(c.get("forked", 0) for c in sim_calls)
    restores = sum(c.get("restored", 0) for c in sim_calls)
    path = len(sim_calls) * cfg.lookup_s + len(executed) * (cfg.insert_s + cfg.exec_overhead_s)
    ledger = {
        "avoided_s": sum(c["lat_none"] for c in reused),
        "inflight_wait_s": inflight,
        "lock_wait_s": sum(c.get("lock_wait", 0.0) for c in sim_calls),
        "replay_s": sum(c.get("replay_s", 0.0) for c in sim_calls),
        "snapshot_s": forks * cfg.fork_cost_s,
        "restore_s": restores * cfg.restore_cost_s,
        "path_cost_s": path,
    }
    ledger["net_call_level_s"] = ledger["avoided_s"] - sum(v for k, v in ledger.items() if k != "avoided_s")
    ledger["tool_time_none_s"] = sum(c["lat_none"] for c in sim_calls)
    return ledger


# ------------------------------------------------------------ 6. outliers in live metrics


def live_outliers(metrics_rows: list[dict[str, Any]], min_elapsed_s: float = 5.0, top: int = 10) -> list[dict[str, Any]]:
    """Slow reuse events in tvcache-metrics.jsonl and what else was running then.

    Each row's interval is [ts - elapsed_s, ts]. A slow "hit" overlapping a long
    call from another rollout of the same task is consistent with waiting on the
    gateway lock rather than on the cache.
    """
    tools = [r for r in metrics_rows if r.get("event") == "tool" and isinstance(r.get("elapsed_s"), (int, float))]
    out = []
    slow = sorted((r for r in tools if r.get("source") in REUSE_SOURCES and r["elapsed_s"] >= min_elapsed_s),
                  key=lambda r: -r["elapsed_s"])[:top]
    for r in slow:
        a0, a1 = r["ts"] - r["elapsed_s"], r["ts"]
        overlap = [
            o for o in tools
            if o is not r and o.get("task_id") == r.get("task_id") and o.get("rollout_id") != r.get("rollout_id")
            and (o["ts"] - o["elapsed_s"]) < a1 and o["ts"] > a0
        ]
        longest = max(overlap, key=lambda o: o["elapsed_s"], default=None)
        out.append({
            "task_id": r.get("task_id"),
            "rollout_id": r.get("rollout_id"),
            "tool": r.get("tool"),
            "source": r.get("source"),
            "elapsed_s": r["elapsed_s"],
            "overlapping_other_rollout_calls": len(overlap),
            "longest_overlap_s": None if longest is None else longest["elapsed_s"],
            "longest_overlap_source": None if longest is None else longest.get("source"),
            "likely_lock_wait": bool(longest and longest["elapsed_s"] >= 0.5 * r["elapsed_s"]),
        })
    return out


# ------------------------------------------------------------ 7. latency scaling


def scale_sweep(
    calls: list[dict[str, Any]],
    sessions: list[dict[str, Any]] | None,
    presets: Iterable[str],
    scales: Iterable[float] = (1, 3, 10, 30, 100),
    overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Same trajectories, tool latencies x k; overheads, hit and snapshot costs fixed."""
    rows = []
    for k in scales:
        for name in presets:
            cfg: SimConfig = PRESETS[name].with_(latency_scale=float(k), **(overrides or {}))
            sm = summarize(simulate(calls, cfg), _scaled_sessions(sessions, k))
            rows.append({
                "scale": k,
                "preset": name,
                "per_call_hit_rate": sm["per_call_hit_rate"],
                "tool_wait_saved_rate": sm["tool_wait_saved_rate"],
                "e2e_saved_rate": sm.get("e2e_saved_rate"),
            })
    return rows


def _scaled_sessions(sessions, k):
    if not sessions:
        return sessions
    return [dict(s, tool_wait_s=(s.get("tool_wait_s") or 0.0) * k) for s in sessions]


def break_even_scale(rows: list[dict[str, Any]], preset: str, target: float = 0.0) -> float | None:
    """Smallest latency scale k at which saved rate reaches ``target`` (log-linear interpolation)."""
    import math

    pts = sorted((r["scale"], r["tool_wait_saved_rate"]) for r in rows if r["preset"] == preset and r["tool_wait_saved_rate"] is not None)
    for (k0, y0), (k1, y1) in zip(pts, pts[1:]):
        if y0 >= target:
            return k0
        if y0 < target <= y1:
            f = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
            return math.exp(math.log(k0) + f * (math.log(k1) - math.log(k0)))
    if pts and pts[-1][1] >= target:
        return pts[-1][0]
    return None


# ------------------------------------------------------------ 8. regime map


def reuse_eligible_latency(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean latency of calls repeating an earlier call (same key) from another trial of the task.

    Workload-only property (no cache model): how expensive the repeated work is.
    """
    first_seen: dict[tuple[str, str], tuple[float, str]] = {}
    rep = []
    for r in sorted(calls, key=lambda r: (r.get("start") or 0.0)):
        k = (r["task"], r["key"])
        if k in first_seen and first_seen[k][1] != r["trial"] and r.get("latency") is not None:
            rep.append(r["latency"])
        first_seen.setdefault(k, (r.get("start") or 0.0, r["trial"]))
    allv = [r["latency"] for r in calls if r.get("latency") is not None]
    return {
        "repeated_calls": len(rep),
        "repeated_fraction": len(rep) / len(allv) if allv else None,
        "mean_repeated_latency_s": (sum(rep) / len(rep)) if rep else None,
        "mean_latency_s": (sum(allv) / len(allv)) if allv else None,
    }


# ------------------------------------------------------------ figures


_INK, _INK2, _GRID = "#191919", "#666666", "#e6e6e6"
_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]  # reference categorical order


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_INK2)
    ax.tick_params(colors=_INK2, labelsize=9)
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_latency_cdf(split: dict[str, Any], path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for (label, vals), color in zip((("All calls", split["all_values"]), ("Reused calls", split["reused_values"])), _SERIES):
        if not vals:
            continue
        vals = [max(v, 1e-3) for v in vals]
        ys = [(i + 1) / len(vals) for i in range(len(vals))]
        ax.step(vals, ys, where="post", color=color, linewidth=2, label=f"{label} (n={len(vals)})")
    ax.set_xscale("log")
    ax.set_xlabel("No-cache tool latency (s, log scale)", color=_INK)
    ax.set_ylabel("Fraction of calls ≤ x", color=_INK)
    ax.set_title(title, color=_INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scale_sweep(rows: list[dict[str, Any]], path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    presets = list(dict.fromkeys(r["preset"] for r in rows))
    for name, color in zip(presets, _SERIES):
        pts = sorted((r["scale"], r["tool_wait_saved_rate"]) for r in rows if r["preset"] == name and r["tool_wait_saved_rate"] is not None)
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], color=color, linewidth=2, marker="o", markersize=5, label=name)
    ax.axhline(0, color=_INK2, linewidth=1)
    lows = [100 * r["tool_wait_saved_rate"] for r in rows if r["tool_wait_saved_rate"] is not None]
    if lows and min(lows) < -50:
        ax.set_ylim(bottom=-50)
        ax.text(0.01, 0.02, "y-axis clipped at −50% (see regime.md for exact values)", transform=ax.transAxes,
                fontsize=8, color=_INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Tool latency multiplier k (same trajectories)", color=_INK)
    ax.set_ylabel("Tool-wait saved (%)", color=_INK)
    ax.set_title(title, color=_INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_regime_map(points: list[dict[str, Any]], path, title: str, overhead_s: float, hit_cost_s: float) -> None:
    """x: mean no-cache latency per call; y: simulated tool-wait saved. Curves: H - (o + h c)/L."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [p for p in points if p.get("mean_latency_s") and p.get("saved_rate") is not None]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    if pts:
        xs = [p["mean_latency_s"] for p in pts]
        lo, hi = min(xs) / 3, max(xs) * 3
        grid = [lo * (hi / lo) ** (i / 99) for i in range(100)]
        Hs = sorted(p["H"] for p in pts if p.get("H"))
        for H, ls in ((Hs[len(Hs) // 2] if Hs else 0.1, "-"),):
            h = statistics.median([p["h"] for p in pts if p.get("h") is not None] or [0.0])
            ax.plot(grid, [100 * (H - (overhead_s + h * hit_cost_s) / L) for L in grid], color=_INK2, linewidth=1.5,
                    linestyle=ls, label=f"break-even model (H={H:.2f}, o={overhead_s:.2f}s)")
        ymin = max(-50, min(-10, min(100 * p["saved_rate"] for p in pts) - 5))
        ymax = max(20, max(100 * p["saved_rate"] for p in pts) + 5)
        n_off = 0
        for p, color in zip(pts, _SERIES * 4):
            y = 100 * p["saved_rate"]
            off = y < ymin
            yd = ymin + 0.03 * (ymax - ymin) if off else y
            ax.scatter([p["mean_latency_s"]], [yd], s=70 if off else 60, color=color, edgecolor="white", linewidth=2,
                       zorder=3, marker="v" if off else "o")
            if off:
                n_off += 1
                ax.annotate(f"{p['label']}: {y:,.0f}% (off scale)", (p["mean_latency_s"], yd), textcoords="offset points",
                            xytext=(4, 10 + 14 * (n_off - 1)), fontsize=8, color=_INK,
                            arrowprops={"arrowstyle": "-", "color": _INK2, "linewidth": 0.6})
            else:
                ax.annotate(p["label"], (p["mean_latency_s"], yd), textcoords="offset points", xytext=(6, 6), fontsize=9, color=_INK)
        ax.set_xscale("log")
        ax.set_ylim(ymin, ymax)
    ax.axhline(0, color=_INK2, linewidth=1)
    ax.set_xlabel("Mean no-cache tool latency per call (s, log scale)", color=_INK)
    ax.set_ylabel("Tool-wait saved (%)", color=_INK)
    ax.set_title(title, color=_INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
