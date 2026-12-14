#!/usr/bin/env python3
"""Poster experiments on WildClawBench: None vs TVCache vs Parallel TVCache (ours), simulated replay.

  python scripts/replay/poster_experiments.py results/replay/wildclaw-*/ --out results/replay/poster --jobs 16
  # re-draw only (reads <out>/data.json):
  python scripts/replay/poster_experiments.py --out results/replay/poster --replot

Input: the replayed WildClaw slice dirs (each with calls.jsonl; .log files and other matches are skipped).
Every experiment runs on each slice and on all slices pooled ("All WildClaw", task ids prefixed by slice).
Cost profile = tmax8-mac (per-call overhead and snapshot costs fitted to the live gateway) unless --profile.

  E1 characterization   how often agents call tools in parallel (per slice) + calls-per-turn tail
  E2 main comparison    per-call hit, full-turn hit, tool wait vs no cache (measured costs; free cache path as ticks)
  E3 cost vs benefit    tool wait added by the cache path (same path, reuse off) vs changed by hits — pooled
  E4 latency sweep      tool latencies x1..x100: where each design breaks even — pooled, band = range over slices
  E5 hits → time        per-call hit → call time reused → full-turn hit → tool wait saved (free path)
  Fair-comparison variants (main + noreuse runs only, no sweep):
    tvcache_nolock       TVCache keys/storage, but no gateway lock (same executor as ours)
    parallel_nocoalesce  ours without in-flight joins (stored hits only)
  For every "main" run, per-task counts are saved so poster_final.py can draw task-level bootstrap CIs.
Figures p1..p5 (.pdf + .png) sized for a poster; every number in poster_numbers.md.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from parallel_tvcache.replay_sim.calls import characterize, load_calls, load_sessions  # noqa: E402
from parallel_tvcache.replay_sim.metrics import summarize  # noqa: E402
from parallel_tvcache.replay_sim.simulate import PRESETS, PROFILES, simulate  # noqa: E402

# ------------------------------------------------------------------ style (validated default palette, light)
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
SYS = {  # preset → (legend name, color)
    "none": ("No cache", "#9c9c9c"),
    "tvcache_seq": ("TVCache", "#f47230"),
    "parallel": ("Parallel TVCache (ours)", "#257de0"),
    "parallel_bashro": ("Ours + read-only bash", "#0f4a96"),
    "tvcache_nolock": ("TVCache, no gateway lock", "#f9a57c"),
    "parallel_nocoalesce": ("Ours, no in-flight joins", "#7fb2ee"),
}
LIGHT = {"tvcache_seq": "#fbc3a4", "parallel": "#9dc8f7", "parallel_bashro": "#84b9f3",
         "tvcache_nolock": "#fcd2bc", "parallel_nocoalesce": "#c3dcf8"}
# Fair-comparison variants: (base preset, overrides). Each changes one thing, so the gap between
# TVCache and ours can be split into: gateway lock | keys + storage | in-flight joins.
VARIANTS = {
    "tvcache_nolock": ("tvcache_seq", {"locks": "none"}),
    "parallel_nocoalesce": ("parallel", {"coalesce": "none"}),
}
FAIR = ("tvcache_nolock", "parallel_nocoalesce")
STORED, INFLIGHT = ("hit", "turn_hit"), ("inflight", "turn_inflight")
# per-task row: calls, stored-hit calls, in-flight calls, tool turns, full-hit turns,
#               full-hit turns without any in-flight join, tool wait (s), tool wait without cache (s)
PER_TASK_FIELDS = ["calls", "stored", "inflight", "tool_turns", "full_turns", "full_turns_stored", "wait_s",
                   "wait_none_s"]


def cfg_for(preset: str):
    base, over = VARIANTS.get(preset, (preset, {}))
    return PRESETS[base].with_(name=preset, **over)
SLICE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
FREE = {"exec_overhead_s": 0.0, "fork_cost_s": 0.0, "restore_cost_s": 0.0, "lookup_s": 0.0, "insert_s": 0.0}
KEEP = ("per_call_hit_rate", "per_turn_hit_rate", "per_turn_full_hit_rate", "time_weighted_hit_rate", "tool_wait_s",
        "tool_wait_none_s", "tool_wait_saved_rate", "e2e_saved_rate", "calls", "tool_turns")
ALL = "All WildClaw"
# slice label → display name; order = row order (same model across harnesses, then same harness across models)
NAMES = {
    "wildclaw-kimi31-dsh": "Kimi K3.1 Pro · DeepSeek",
    "wildclaw-kimi31-opencode": "Kimi K3.1 Pro · OpenCode",
    "wildclaw-kimi31-claudecode": "Kimi K3.1 Pro · Claude Code",
    "wildclaw-kimi31-openclaw": "Kimi K3.1 Pro · OpenClaw",
    "wildclaw-kimi31-codex": "Kimi K3.1 Pro · Codex",
    "wildclaw-kimi3-dsh": "Kimi K3 · DeepSeek",
    "wildclaw-glm53-dsh": "GLM-5.3-Flash · DeepSeek",
    "wildclaw-dsv41-dsh": "DeepSeek-V4.1-Flash · DeepSeek",
}
FIG5 = ["wildclaw-kimi31-dsh", "wildclaw-kimi31-opencode", "wildclaw-kimi3-dsh"]
PCT = FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
WATERMARK = None


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK,
    })


def name(label: str) -> str:
    return NAMES.get(label, label)


# ------------------------------------------------------------------ data + simulation
DATA: dict[str, tuple[list, list]] = {}


def slice_dirs(args: list[Path]) -> list[Path]:
    """Keep replay dirs only (a shell glob like wildclaw-* also matches the .log files)."""
    dirs = sorted({p.resolve() for p in args if p.is_dir() and (p / "calls.jsonl").exists()}, key=lambda p: p.name)
    order = {k: i for i, k in enumerate(NAMES)}
    return sorted(dirs, key=lambda p: (order.get(p.name, 99), p.name))


def load_all(dirs: list[Path]) -> dict:
    meta = {}
    pooled_c, pooled_s = [], []
    for d in dirs:
        c, s = load_calls(d / "calls.jsonl"), load_sessions(d / "sessions.jsonl")
        DATA[d.name] = (c, s)
        pooled_c += [dict(r, task=f"{d.name}/{r['task']}") for r in c]
        pooled_s += [dict(r, task=f"{d.name}/{r['task']}") for r in s]
    DATA[ALL] = (pooled_c, pooled_s)
    for k, (c, s) in DATA.items():
        ch = characterize(c, s or None)
        meta[k] = {"calls": len(c), "trials": len({(r["task"], r["trial"]) for r in c}),
                   "tasks": len({r["task"] for r in c}), "multi_call_turn_share": ch["parallel_turn_fraction"],
                   "cdf": ch["cdf"]}
        print(f"  {name(k):32s} {len(c):7d} calls  {meta[k]['trials']:4d} attempts  {meta[k]['tasks']:4d} tasks",
              file=sys.stderr)
    return meta


def per_task(res) -> dict[str, list[float]]:
    """Counts per task (see PER_TASK_FIELDS), for task-level bootstrap CIs in poster_final.py."""
    agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0] * len(PER_TASK_FIELDS))
    for c in res.calls:
        a = agg[c["task"]]
        a[0] += 1
        a[1] += c["outcome"] in STORED
        a[2] += c["outcome"] in INFLIGHT
    for t in res.turns:
        if t["n_calls"] <= 0:
            continue
        a = agg[t["task"]]
        oc = t.get("outcomes") or {}
        a[3] += 1
        a[4] += bool(t["full_reuse"])
        a[5] += bool(t["full_reuse"]) and not any(oc.get(k) for k in INFLIGHT)
        a[6] += t["wait"]
        a[7] += t["wait_none"]
    return dict(agg)


def _work(job: tuple) -> tuple:
    ds, kind, preset, seed, scale, over = job
    calls, sessions = DATA[ds]
    cfg = cfg_for(preset).with_(seed=seed, **over)
    if kind == "noreuse":
        cfg = cfg.with_(no_reuse=True)
    if kind == "sweep":
        cfg = cfg.with_(latency_scale=float(scale))
        sessions = [dict(s, tool_wait_s=(s.get("tool_wait_s") or 0.0) * scale) for s in sessions]
    res = simulate(calls, cfg)
    sm = summarize(res, sessions)
    out = {k: sm.get(k) for k in KEEP}
    out["multi_call_hit_rate"] = (sm.get("multi_call") or {}).get("per_call_hit_rate")
    oc, n = sm.get("outcomes") or {}, sm.get("calls") or 0
    out["stored_hit_rate"] = sum(oc.get(k, 0) for k in STORED) / n if n else None
    out["inflight_hit_rate"] = sum(oc.get(k, 0) for k in INFLIGHT) / n if n else None
    if kind == "main":
        out["per_task"] = per_task(res)
    return job[:5], out


def _mean(lst: list[dict]) -> dict:
    """Average one configuration over arrival seeds (per_task: element-wise per task)."""
    out = {}
    for m in lst[0]:
        if m == "per_task":
            out[m] = {t: [sum(x[m][t][i] for x in lst) / len(lst) for i in range(len(row))]
                      for t, row in lst[0][m].items()}
            continue
        vals = [x[m] for x in lst if x.get(m) is not None]
        out[m] = sum(vals) / len(vals) if vals else None
    return out


def run(dirs: list[Path], systems: list[str], profile: dict, seeds: int, scales: list[float], jobs: int) -> dict:
    meta = load_all(dirs)
    todo = []
    for ds in DATA:
        for p in systems:
            cfg = cfg_for(p)
            for s in range(seeds if cfg.cache and cfg.arrival == "random" else 1):
                todo.append((ds, "main", p, s, 1.0, profile))
                todo.append((ds, "ideal", p, s, 1.0, FREE))
                if cfg.cache:
                    todo.append((ds, "noreuse", p, s, 1.0, profile))
                if p not in VARIANTS:  # the latency sweep is only drawn for the headline systems
                    todo += [(ds, "sweep", p, s, k, profile) for k in scales]
    todo.sort(key=lambda j: j[0] != ALL)  # the big pooled jobs first, so workers finish together
    print(f"{len(todo)} simulations on {jobs} worker(s) …", file=sys.stderr, flush=True)
    t0, res = time.time(), {}
    pool = cf.ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) if jobs > 1 else None
    it = pool.map(_work, todo, chunksize=1) if pool else map(_work, todo)
    for i, (key, out) in enumerate(it, 1):
        res[key] = out
        if i % max(1, len(todo) // 20) == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  [{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
    if pool:
        pool.shutdown()
    agg: dict = {}
    for (ds, kind, p, s, k), out in res.items():
        agg.setdefault(ds, {}).setdefault(kind, {}).setdefault(p, {}).setdefault(str(float(k)), []).append(out)
    for ds in agg:
        for kind in agg[ds]:
            for p in agg[ds][kind]:
                for k, lst in agg[ds][kind][p].items():
                    agg[ds][kind][p][k] = _mean(lst)
    slices = [d.name for d in dirs]
    return {"meta": meta, "slices": slices, "systems": systems, "scales": scales, "seeds": seeds,
            "profile": profile, "results": agg}


# ------------------------------------------------------------------ helpers
def R(d, ds, kind, p, k=1.0):
    return ((d["results"].get(ds, {}).get(kind, {}).get(p, {})) or {}).get(str(float(k))) or {}


def rel_wait(d, ds, kind, p, k=1.0):
    r = R(d, ds, kind, p, k)
    return r["tool_wait_s"] / r["tool_wait_none_s"] if r.get("tool_wait_none_s") else None


def rows(d) -> list[str]:
    return [ALL] + d["slices"]


def save(fig, out: Path, fname: str, fmts) -> None:
    if WATERMARK:
        fig.text(0.5, 0.5, WATERMARK, ha="center", va="center", rotation=22, fontsize=26, color="#ec4647",
                 alpha=0.35, fontweight="bold", zorder=100)
    for f in fmts:
        fig.savefig(out / f"{fname}.{f}")
    plt.close(fig)
    print(f"  {fname}.{{{','.join(fmts)}}}", file=sys.stderr)


def row_axis(ax, labels, y):
    ax.set_yticks(y, labels)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab == ALL:
            t.set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if y:  # shade the pooled row and separate it from the slices
        ax.axhspan(y[0] - 0.5, y[0] + 0.5, color=BAND, zorder=0, linewidth=0)


# ------------------------------------------------------------------ P1 characterization
def p1(d, out, fmts):
    rs = rows(d)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    v = [d["meta"][r]["multi_call_turn_share"] or 0 for r in rs]
    y = list(range(len(rs)))[::-1]
    a.barh(y, v, height=0.62, color=[INK if r == ALL else INK2 for r in rs], linewidth=0)
    for yi, vi in zip(y, v):
        a.text(vi + max(v) * 0.02, yi, f"{100 * vi:.1f}%", va="center", fontsize=9, color=INK)
    row_axis(a, [name(r) for r in rs], y)
    a.set_xlim(0, max(v) * 1.25 if max(v) else 1)
    a.xaxis.set_major_formatter(PCT)
    a.set_xlabel("Turns with more than one tool call")
    a.set_title("(a) Turns with parallel tool calls")
    lows = []
    picks = [ALL] + [s for s in ("wildclaw-kimi31-opencode", "wildclaw-kimi31-claudecode", "wildclaw-kimi31-codex")
                     if s in d["meta"]]
    for i, r in enumerate(picks):
        cdf = [x for x in d["meta"][r]["cdf"] if x["calls_per_turn"] >= 1]
        tot = sum(x["turns"] for x in cdf)
        ge = [(k, sum(x["turns"] for x in cdf if x["calls_per_turn"] >= k) / tot) for k in range(1, 11)] if tot else []
        ge = [(k, g) for k, g in ge if g > 0]
        if not ge:
            continue
        lows.append(ge[-1][1])
        b.plot(*zip(*ge), color=INK if r == ALL else SLICE_COLORS[i], linewidth=2.2 if r == ALL else 1.6,
               marker="o", markersize=3.5, label=name(r))
    b.set_yscale("log")
    b.minorticks_off()
    ticks = [t for t in (1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003) if t >= min(lows or [0.01]) / 3]
    b.set_yticks(ticks, [f"{100 * t:g}%" for t in ticks])
    b.set_ylim(min(ticks) * 0.8, 1.3)
    b.set_xlim(0.8, 10.2)
    b.set_xlabel("Calls in the turn (k)")
    b.set_ylabel("Tool-calling turns with ≥ k calls")
    b.tick_params(axis="y", colors=INK2)
    b.legend(frameon=False, loc="upper right", fontsize=8.5)
    b.set_title("(b) Calls per turn")
    fig.tight_layout()
    save(fig, out, "p1_parallel_frequency", fmts)


# ------------------------------------------------------------------ P2 main comparison
def p2(d, out, fmts):
    rs, cache_sys = rows(d), [p for p in d["systems"] if p != "none"]
    n, m = len(rs), len(cache_sys)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 0.42 * n + 1.6), sharey=True)
    y = list(range(n))[::-1]
    h = 0.78 / m
    off = lambda j: (m - 1) / 2 * h - j * h  # noqa: E731  first system on top within a row
    panels = (("per_call_hit_rate", "(a) Per-call hit rate"), ("per_turn_full_hit_rate", "(b) Full-turn hit rate"))
    for ax, (metric, title) in zip(axes, panels):
        top = 0.0
        for j, p in enumerate(cache_sys):
            vals = [R(d, r, "main", p).get(metric) or 0.0 for r in rs]
            ax.barh([yi + off(j) for yi in y], vals, h * 0.9, color=SYS[p][1], linewidth=0)
            ax.text(vals[0], y[0] + off(j), f" {100 * vals[0]:.1f}%", va="center", fontsize=8.5, color=INK,
                    fontweight="bold")
            top = max(top, *vals)
        ax.set_xlim(0, top * 1.22 + 0.002)
        ax.xaxis.set_major_formatter(PCT)
        ax.set_title(title)
    row_axis(axes[0], [name(r) for r in rs], y)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.axhspan(y[0] - 0.5, y[0] + 0.5, color=BAND, zorder=0, linewidth=0)
    ax = axes[2]
    allv = [1.0]
    for j, p in enumerate(cache_sys):
        vals = [rel_wait(d, r, "main", p) for r in rs]
        ideal = [rel_wait(d, r, "ideal", p) for r in rs]
        ax.barh([yi + off(j) for yi in y], [v or 0 for v in vals], h * 0.9, color=SYS[p][1], linewidth=0)
        for yi, vi in zip(y, ideal):
            if vi is not None:
                ax.plot([vi, vi], [yi + off(j) - h * 0.42, yi + off(j) + h * 0.42], color=INK, linewidth=1.6)
        if vals[0] is not None:
            ax.text(vals[0], y[0] + off(j), f" {100 * vals[0]:.0f}%", va="center", fontsize=8.5, color=INK,
                    fontweight="bold")
        allv += [v for v in vals + ideal if v]
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.text(1.0, y[-1] - 0.75, " No cache = 100%", fontsize=8.5, color=INK2, va="center")
    if max(allv) / min(allv) > 8:
        ax.set_xscale("log")
        ax.minorticks_off()
        ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if min(allv) / 1.5 <= t <= max(allv) * 1.5]
        ax.set_xticks(ticks, [f"{100 * t:g}%" for t in ticks])
    else:
        ax.set_xlim(0, max(allv) * 1.2)
        ax.xaxis.set_major_formatter(PCT)
    ax.set_ylim(y[-1] - 1.1, y[0] + 0.6)
    ax.set_title("(c) Tool wait vs no cache (lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SYS[p][1]) for p in cache_sys] + \
              [plt.Line2D([], [], color=INK, linewidth=1.6)]
    labels = [SYS[p][0] for p in cache_sys] + ["Same design with a free cache path"]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "p2_main_comparison", fmts)


# ------------------------------------------------------------------ P3 cost vs benefit (pooled)
def p3(d, out, fmts):
    cache_sys = [p for p in d["systems"] if p != "none"]
    fig, ax = plt.subplots(figsize=(6.4, 0.75 * len(cache_sys) + 1.7))
    y = list(range(len(cache_sys)))[::-1]
    lo = hi = 0.0
    for yi, p in zip(y, cache_sys):
        r, nr = R(d, ALL, "main", p), R(d, ALL, "noreuse", p)
        if not r.get("tool_wait_none_s") or not nr:
            continue
        w0 = r["tool_wait_none_s"]
        cost = (nr["tool_wait_s"] - w0) / w0  # same cache path, reuse switched off
        net = (r["tool_wait_s"] - w0) / w0  # with reuse
        ax.barh(yi + 0.17, cost, 0.3, color=LIGHT[p], linewidth=0)
        ax.barh(yi - 0.17, net - cost, 0.3, left=cost, color=SYS[p][1], linewidth=0)
        ax.scatter([net], [yi - 0.17], marker="D", s=30, color=INK, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(f"net {100 * net:+.0f}%", (max(cost, net), yi - 0.17), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=INK, fontweight="bold")
        ax.annotate(f"path {100 * cost:+.0f}%", (cost, yi + 0.17), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
        lo, hi = min(lo, cost, net), max(hi, cost, net)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(y, [SYS[p][0] for p in cache_sys])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    span = hi - lo or 1
    ax.set_xlim(lo - 0.05 * span, hi + 0.35 * span)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:+.0f}%"))
    ax.set_xlabel("Change in tool wait vs no cache (All WildClaw)")
    ax.set_title("Where the time goes (measured costs)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#c2c2c2"), plt.Rectangle((0, 0), 1, 1, color=INK2),
               plt.Line2D([], [], marker="D", color=INK, linestyle="")]
    ax.legend(handles, ["Cache path, reuse off (locks, snapshots, overhead)", "Effect of hits (incl. replaying skipped state)",
                        "Net"], frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.28), ncol=1, fontsize=9)
    fig.tight_layout()
    save(fig, out, "p3_cost_vs_benefit", fmts)


# ------------------------------------------------------------------ P4 latency sweep (pooled + band over slices)
def _break_even(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 <= 1.0:
            return x0
        if y1 <= 1.0:
            f = math.log(y0) / (math.log(y0) - math.log(y1))
            return math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
    return pts[-1][0] if pts and pts[-1][1] <= 1.0 else None


def p4(d, out, fmts):
    xs = d["scales"]
    cache_sys = [p for p in d["systems"] if p != "none" and R(d, ALL, "sweep", p, xs[0])]
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    allv = [1.0]
    ax.axhline(1.0, color=SYS["none"][1], linewidth=1.8)
    ax.text(xs[0], 1.0, " No cache", ha="left", va="top", fontsize=9, color=INK2)
    for p in cache_sys:
        per = [[rel_wait(d, s, "sweep", p, k) for k in xs] for s in d["slices"]]
        lo = [min(v[i] for v in per if v[i]) if any(v[i] for v in per) else None for i in range(len(xs))]
        hi = [max(v[i] for v in per if v[i]) if any(v[i] for v in per) else None for i in range(len(xs))]
        if all(v is not None for v in lo + hi):
            ax.fill_between(xs, lo, hi, color=SYS[p][1], alpha=0.12, linewidth=0)
            allv += lo + hi
        ys = [rel_wait(d, ALL, "sweep", p, k) for k in xs]
        ax.plot(xs, ys, color=SYS[p][1], linewidth=2.4, marker="o", markersize=5, markeredgecolor="white",
                label=f"{SYS[p][0]}, all slices")
        allv += [v for v in ys if v]
        be = _break_even(xs, ys)
        if p == "parallel":
            msg = (f"ours breaks even at ×{be:.0f}" if be and be >= 1.5 else "ours ≤ no cache at ×1") if be else \
                  f"ours: no break-even ≤ ×{xs[-1]:g}"
            ax.text(0.98, 0.95, msg, transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=SYS[p][1],
                    fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks(xs, [f"×{k:g}" for k in xs])
    allv = [v for v in allv if v]
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 50) if min(allv) / 1.2 <= t <= max(allv) * 1.2]
    ax.set_yticks(ticks, [f"{100 * t:g}%" for t in ticks])
    ax.set_ylim(min(allv) / 1.15, max(allv) * 1.15)
    ax.tick_params(axis="y", colors=INK2)
    ax.set_xlabel("Tool latency multiplier (×1 = recorded class medians)")
    ax.set_ylabel("Tool wait vs no cache")
    ax.set_title("When does caching pay off? (All WildClaw)")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.15))
    labels.append("Range over the 8 slices")
    ax.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
    fig.tight_layout()
    save(fig, out, "p4_latency_sweep", fmts)


# ------------------------------------------------------------------ P5 hits → time
STAGES = [("per_call_hit_rate", "Calls\nhit"), ("time_weighted_hit_rate", "Call time\nreused"),
          ("per_turn_full_hit_rate", "Turns\nfully hit"), ("tool_wait_saved_rate", "Tool wait\nsaved")]


def p5(d, out, fmts, preset="parallel"):
    picks = [ALL] + [s for s in FIG5 if s in d["slices"]]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    x = list(range(len(STAGES)))
    ys = {}
    for i, r in enumerate(picks):
        v = R(d, r, "ideal", preset)
        ys[r] = [max(0.0, v.get(k) or 0.0) for k, _ in STAGES]
        col = INK if r == ALL else SLICE_COLORS[(i - 1) % len(SLICE_COLORS)]
        ax.plot(x, ys[r], color=col, linewidth=2.6 if r == ALL else 1.8, marker="o", markersize=5.5,
                markeredgecolor="white", zorder=3 if r == ALL else 2)
        ys[r] = (ys[r], col)
    top = max(max(v) for v, _ in ys.values()) or 0.01
    placed = []
    for r in sorted(ys, key=lambda k: -ys[k][0][0]):  # left-side direct labels, nudged apart
        v0, col = ys[r][0][0], ys[r][1]
        yl = v0 if not placed or placed[-1] - v0 >= 0.08 * top else placed[-1] - 0.08 * top
        placed.append(yl)
        ax.text(-0.12, yl, f"{name(r)}  {100 * v0:.1f}%", ha="right", va="center", fontsize=8.5, color=INK,
                fontweight="bold" if r == ALL else "normal")
        ax.plot([-0.1, -0.02], [yl, v0], color=col, linewidth=1)
    last = max(v[-1] for v, _ in ys.values())
    ax.annotate(f"≤ {100 * last:.1f}%\nof tool wait", (x[-1], last), xytext=(x[-1], 0.45 * top), ha="center",
                va="bottom", fontsize=9, fontweight="bold", color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8, "shrinkB": 5})
    ax.set_xticks(x, [s for _, s in STAGES])
    ax.set_xlim(-0.05, len(STAGES) - 0.7)
    ax.set_ylim(0, top * 1.12)
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    ax.yaxis.set_major_formatter(PCT)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_title(f"{SYS[preset][0]}: hits ≠ time saved (free cache path)", loc="right")
    fig.tight_layout()
    save(fig, out, "p5_hits_vs_time", fmts)


# ------------------------------------------------------------------ numbers
def numbers(d) -> str:
    p = lambda v: "—" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    cache_sys = [s for s in d["systems"] if s != "none"]
    L = ["# Poster numbers — WildClawBench, simulated replay", "",
         f"Cost profile: {d.get('profile_name', '')} {d['profile']} · TVCache arrival orders averaged: {d['seeds']}", ""]
    hdr = "| Slice | Attempts | Calls | Multi-call turns | " + " | ".join(
        f"{SYS[s][0]}: {m}" for s in cache_sys for m in ("call hit", "full-turn hit", "wait vs none", "wait (free path)")) + " |"
    L += [hdr, "|" + "---|" * (4 + 4 * len(cache_sys))]
    for r in rows(d):
        m = d["meta"][r]
        cells = []
        for s in cache_sys:
            x = R(d, r, "main", s)
            cells += [p(x.get("per_call_hit_rate")), p(x.get("per_turn_full_hit_rate")), p(rel_wait(d, r, "main", s)),
                      p(rel_wait(d, r, "ideal", s))]
        nm = f"**{name(r)}**" if r == ALL else name(r)
        L.append(f"| {nm} | {m['trials']} | {m['calls']} | {p(m['multi_call_turn_share'])} | " + " | ".join(cells) + " |")
    L += ["", "## All WildClaw: cost vs benefit and break-even", "",
          "| System | Multi-call-turn hit | Path cost (reuse off) | Net with reuse | Effect of hits | Break-even ×k |",
          "|---|---:|---:|---:|---:|---:|"]
    for s in cache_sys:
        r, nr = R(d, ALL, "main", s), R(d, ALL, "noreuse", s)
        w0 = r.get("tool_wait_none_s")
        cost = (nr["tool_wait_s"] - w0) / w0 if nr and w0 else None
        net = (r["tool_wait_s"] - w0) / w0 if w0 else None
        swept = bool(R(d, ALL, "sweep", s, d["scales"][0]))
        be = _break_even(d["scales"], [rel_wait(d, ALL, "sweep", s, k) for k in d["scales"]]) if swept else None
        be_txt = "— (not swept)" if not swept else ("none ≤ ×%g" % d["scales"][-1] if be is None else f"×{be:.1f}")
        L.append(f"| {SYS[s][0]} | {p(r.get('multi_call_hit_rate'))} | {p(cost)} | {p(net)} | "
                 f"{p(None if cost is None or net is None else net - cost)} | {be_txt} |")
    L += ["", "Tool wait = per turn, the slowest call (parallel calls overlap), summed. Path cost = same cache path with "
          "reuse switched off, minus no cache. Break-even = tool-latency multiplier at which tool wait ≤ no cache.",
          "Hit rates are exact for the replayed trajectories. Times use per-class latencies borrowed from TMax-8 and the "
          "cost profile, so they are estimates."]
    return "\n".join(L) + "\n"


def main() -> int:
    global WATERMARK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slices", nargs="*", type=Path, help="WildClaw slice dirs (globs from the shell are fine)")
    ap.add_argument("--out", type=Path, default=Path("results/replay/poster"))
    ap.add_argument("--profile", default="tmax8-mac", choices=sorted(PROFILES))
    ap.add_argument("--with-bashro", action="store_true", help="also show 'ours + read-only bash'")
    ap.add_argument("--no-fair", action="store_true",
                    help="skip the fair-comparison variants (TVCache without lock, ours without in-flight joins)")
    ap.add_argument("--seeds", type=int, default=5, help="arrival orders averaged for TVCache (random arrival)")
    ap.add_argument("--scales", default="1,3,10,30,100")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--replot", action="store_true", help="only redraw from <out>/data.json")
    ap.add_argument("--formats", default="pdf,png")
    ap.add_argument("--watermark", help=argparse.SUPPRESS)
    a = ap.parse_args()
    WATERMARK = a.watermark
    style()
    a.out.mkdir(parents=True, exist_ok=True)
    dpath = a.out / "data.json"
    if a.replot:
        d = json.loads(dpath.read_text())
    else:
        dirs = slice_dirs(a.slices)
        if not dirs:
            raise SystemExit("no slice dirs with calls.jsonl — pass e.g. results/replay/wildclaw-*/")
        print(f"{len(dirs)} slices:", file=sys.stderr)
        systems = ["none", "tvcache_seq", "parallel"] + ([] if a.no_fair else list(FAIR)) + \
                  (["parallel_bashro"] if a.with_bashro else [])
        d = run(dirs, systems, dict(PROFILES[a.profile]), a.seeds, [float(x) for x in a.scales.split(",")], a.jobs)
        d["profile_name"] = a.profile
        dpath.write_text(json.dumps(d, indent=1) + "\n")
    fmts = [f for f in a.formats.split(",") if f]
    for f in (p1, p2, p3, p4, p5):
        f(d, a.out, fmts)
    (a.out / "poster_numbers.md").write_text(numbers(d))
    print(f"  poster_numbers.md → {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
