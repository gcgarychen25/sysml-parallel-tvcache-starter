#!/usr/bin/env python3
"""Poster experiments: None vs TVCache vs Parallel TVCache (ours), simulated on recorded cache-OFF trajectories.

  python scripts/replay/poster_experiments.py \
      --dataset "TMAX=results/replay/tmax8-none" \
      --dataset "DeepSWE=results/replay/A1,results/replay/A2b" \
      --dataset "WildClaw=results/replay/wildclaw-*" \
      --out results/replay/poster --jobs 16
  # re-draw only (reads <out>/data.json):  ... --out results/replay/poster --replot

Each --dataset is NAME=dir[,dir...] (globs ok); several dirs are pooled (task ids prefixed by dir name).
Experiments per dataset (cost profile = tmax8-mac, fitted to the live gateway, unless --profile):
  E1 characterization       multi-call turn share, calls-per-turn tail
  E2 main comparison        per-call hit, full-turn hit, tool wait vs None (measured costs + free cache path)
  E3 cost vs benefit        tool wait added by the cache path (same path, reuse off) vs removed by hits
  E4 tool-latency sweep     same trajectories with tool latencies x1..x100: where each design breaks even
  E5 hits → time            per-call hit → call time reused → full-turn hit → tool wait saved (free path)
Figures p1..p5 (.pdf + .png) sized for a poster column; numbers in poster_numbers.md.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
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

from parallel_tvcache.replay.calls import characterize, load_calls, load_sessions, resolve_calls_path  # noqa: E402
from parallel_tvcache.replay.metrics import summarize  # noqa: E402
from parallel_tvcache.replay.simulate import PRESETS, PROFILES, simulate  # noqa: E402

# ------------------------------------------------------------------ style (validated default palette, light)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SYS = {  # preset → (legend name, color)
    "none": ("No cache", "#9c9c9c"),
    "tvcache_seq": ("TVCache", "#f47230"),
    "parallel": ("Parallel TVCache (ours)", "#257de0"),
    "parallel_bashro": ("Ours + read-only bash", "#0f4a96"),
}
LIGHT = {"tvcache_seq": "#fbc3a4", "parallel": "#9dc8f7", "parallel_bashro": "#84b9f3"}
DS_STYLE = ["-", "--", ":", "-."]
FREE = {"exec_overhead_s": 0.0, "fork_cost_s": 0.0, "restore_cost_s": 0.0, "lookup_s": 0.0, "insert_s": 0.0}
KEEP = ("per_call_hit_rate", "per_turn_hit_rate", "per_turn_full_hit_rate", "time_weighted_hit_rate", "tool_wait_s",
        "tool_wait_none_s", "tool_wait_saved_rate", "e2e_saved_rate", "calls", "tool_turns")
PCT = FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
WATERMARK = None


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK,
    })


# ------------------------------------------------------------------ data
DATA: dict[str, tuple[list, list]] = {}


def load_dataset(spec: str) -> tuple[str, list, list, list[str]]:
    name, _, paths = spec.partition("=")
    dirs = []
    for p in paths.split(","):
        dirs += sorted(glob.glob(p.strip().rstrip("/"))) or [p.strip()]
    calls, sessions = [], []
    for d in dirs:
        cp = resolve_calls_path(Path(d))
        c, s = load_calls(cp), load_sessions(cp.with_name("sessions.jsonl"))
        if len(dirs) > 1:
            tag = Path(d).name
            c = [dict(r, task=f"{tag}/{r['task']}") for r in c]
            s = [dict(r, task=f"{tag}/{r['task']}") for r in s]
        calls += c
        sessions += s
    return name, calls, sessions, dirs


def _work(job: tuple) -> tuple:
    ds, kind, preset, seed, scale, over = job
    calls, sessions = DATA[ds]
    cfg = PRESETS[preset].with_(seed=seed, **over)
    if kind == "noreuse":
        cfg = cfg.with_(no_reuse=True)
    if kind == "sweep":
        cfg = cfg.with_(latency_scale=float(scale))
        sessions = [dict(s, tool_wait_s=(s.get("tool_wait_s") or 0.0) * scale) for s in sessions]
    sm = summarize(simulate(calls, cfg), sessions)
    out = {k: sm.get(k) for k in KEEP}
    out["multi_call_hit_rate"] = (sm.get("multi_call") or {}).get("per_call_hit_rate")
    return job[:5], out


def run(datasets: list[str], systems: list[str], profile: dict, seeds: int, scales: list[float], jobs: int) -> dict:
    meta = {}
    for spec in datasets:
        name, calls, sessions, dirs = load_dataset(spec)
        DATA[name] = (calls, sessions)
        ch = characterize(calls, sessions or None)
        meta[name] = {"dirs": dirs, "calls": len(calls), "trials": len({(c["task"], c["trial"]) for c in calls}),
                      "tasks": len({c["task"] for c in calls}), "multi_call_turn_share": ch["parallel_turn_fraction"],
                      "cdf": ch["cdf"]}
        print(f"{name}: {len(calls)} calls, {meta[name]['trials']} attempts, {meta[name]['tasks']} tasks "
              f"from {len(dirs)} dir(s)", file=sys.stderr)
    todo = []
    for ds in DATA:
        for p in systems:
            ns = seeds if PRESETS[p].cache and PRESETS[p].arrival == "random" else 1
            for s in range(ns):
                todo.append((ds, "main", p, s, 1.0, profile))
                todo.append((ds, "ideal", p, s, 1.0, FREE))
                if PRESETS[p].cache:
                    todo.append((ds, "noreuse", p, s, 1.0, profile))
                for k in scales:
                    todo.append((ds, "sweep", p, s, k, profile))
    print(f"{len(todo)} simulations on {jobs} worker(s) …", file=sys.stderr, flush=True)
    t0, res = time.time(), {}
    if jobs > 1:
        with cf.ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as ex:
            for i, (key, out) in enumerate(ex.map(_work, todo, chunksize=1), 1):
                res[key] = out
                if i % max(1, len(todo) // 20) == 0:
                    print(f"  {i}/{len(todo)}  [{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
    else:
        for i, j in enumerate(todo, 1):
            key, out = _work(j)
            res[key] = out
            if i % max(1, len(todo) // 20) == 0:
                print(f"  {i}/{len(todo)}  [{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
    # average over seeds
    agg: dict = {}
    for (ds, kind, p, s, k), out in res.items():
        agg.setdefault(ds, {}).setdefault(kind, {}).setdefault(p, {}).setdefault(str(k), []).append(out)
    for ds in agg:
        for kind in agg[ds]:
            for p in agg[ds][kind]:
                for k, lst in agg[ds][kind][p].items():
                    agg[ds][kind][p][k] = {m: (sum(x[m] for x in lst if x[m] is not None) / max(1, sum(1 for x in lst if x[m] is not None))
                                               if any(x[m] is not None for x in lst) else None) for m in lst[0]}
    return {"meta": meta, "systems": systems, "scales": scales, "seeds": seeds, "profile": profile, "results": agg}


# ------------------------------------------------------------------ helpers
def R(d, ds, kind, p, k=1.0):
    return ((d["results"].get(ds, {}).get(kind, {}).get(p, {})) or {}).get(str(float(k))) or {}


def rel_wait(d, ds, kind, p, k=1.0):
    r = R(d, ds, kind, p, k)
    return r["tool_wait_s"] / r["tool_wait_none_s"] if r.get("tool_wait_none_s") else None


def save(fig, out: Path, name: str, fmts) -> None:
    if WATERMARK:
        fig.text(0.5, 0.5, WATERMARK, ha="center", va="center", rotation=22, fontsize=26, color="#ec4647",
                 alpha=0.35, fontweight="bold", zorder=100)
    for f in fmts:
        fig.savefig(out / f"{name}.{f}")
    plt.close(fig)
    print(f"  {name}.{{{','.join(fmts)}}}", file=sys.stderr)


def bar_label(ax, x, y, txt, **kw):
    ax.annotate(txt, (x, y), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                color=INK, **kw)


# ------------------------------------------------------------------ P1 characterization
def p1(d, out, fmts):
    names = list(d["meta"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
    v = [d["meta"][n]["multi_call_turn_share"] or 0 for n in names]
    y = list(range(len(names)))[::-1]
    a.barh(y, v, height=0.6, color=INK2, linewidth=0)
    for yi, vi in zip(y, v):
        a.text(vi + max(v) * 0.02, yi, f"{100 * vi:.1f}%", va="center", fontsize=9, color=INK)
    a.set_yticks(y, names, color=INK)
    a.set_xlim(0, max(v) * 1.3 if max(v) else 1)
    a.xaxis.set_major_formatter(PCT)
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Turns with more than one tool call")
    a.set_title("(a) Parallel turns")
    lows = []
    for i, n in enumerate(names):
        cdf = [r for r in d["meta"][n]["cdf"] if r["calls_per_turn"] >= 1]
        tot = sum(r["turns"] for r in cdf)
        if not tot:
            continue
        ks = list(range(1, 11))
        ge = [sum(r["turns"] for r in cdf if r["calls_per_turn"] >= k) / tot for k in ks]
        ks, ge = zip(*[(k, v) for k, v in zip(ks, ge) if v > 0])
        lows.append(min(ge))
        b.plot(ks, ge, color=INK, linestyle=DS_STYLE[i % 4], linewidth=1.8, label=n, marker="o", markersize=4)
    b.set_yscale("log")
    b.minorticks_off()
    lo = min(lows) if lows else 0.01
    ticks = [t for t in (1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003) if t >= lo / 3]
    b.set_yticks(ticks)
    b.set_ylim(min(ticks) * 0.8, 1.3)
    b.set_xlim(1, 10)
    b.set_xlabel("Calls in the turn (k)")
    b.set_ylabel("Turns with ≥ k calls")
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    b.legend(frameon=False, loc="upper right", handlelength=2.6)
    b.set_title("(b) Calls per tool-calling turn")
    fig.tight_layout()
    save(fig, out, "p1_parallel_frequency", fmts)


# ------------------------------------------------------------------ P2 main comparison
def p2(d, out, fmts):
    names, cache_sys = list(d["meta"]), [p for p in d["systems"] if p != "none"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    panels = (("per_call_hit_rate", "(a) Per-call hit rate"), ("per_turn_full_hit_rate", "(b) Full-turn hit rate"))
    w = 0.8 / len(cache_sys)
    for ax, (metric, title) in zip(axes, panels):
        top = 0
        for j, p in enumerate(cache_sys):
            for i, n in enumerate(names):
                v = R(d, n, "main", p).get(metric) or 0
                x = i - 0.4 + w * (j + 0.5)
                ax.bar(x, v, w * 0.92, color=SYS[p][1], linewidth=0)
                bar_label(ax, x, v, f"{100 * v:.1f}")
                top = max(top, v)
        ax.set_ylim(0, top * 1.25 + 0.005)
        ax.set_xticks(range(len(names)), names, color=INK)
        ax.yaxis.set_major_formatter(PCT)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title)
    ax = axes[2]
    allp = d["systems"]
    w = 0.8 / len(allp)
    vals = []
    for j, p in enumerate(allp):
        for i, n in enumerate(names):
            v, vi = rel_wait(d, n, "main", p), rel_wait(d, n, "ideal", p)
            if v is None:
                continue
            x = i - 0.4 + w * (j + 0.5)
            ax.bar(x, v, w * 0.92, color=SYS[p][1], linewidth=0)
            bar_label(ax, x, v, f"{100 * v:.0f}")
            vals.append(v)
            if p != "none" and vi is not None:
                ax.plot([x - w * 0.42, x + w * 0.42], [vi, vi], color=INK, linewidth=1.6, solid_capstyle="butt")
                vals.append(vi)
    ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--", zorder=0)
    if vals and max(vals) / max(min(vals), 1e-9) > 8:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    else:
        ax.set_ylim(0, max(vals) * 1.18)
        ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(range(len(names)), names, color=INK)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("(c) Tool wait vs no cache (lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SYS[p][1]) for p in allp]
    labels = [SYS[p][0] for p in allp]
    handles.append(plt.Line2D([], [], color=INK, linewidth=1.6))
    labels.append("Free cache path (no overhead)")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "p2_main_comparison", fmts)


# ------------------------------------------------------------------ P3 cost vs benefit
def p3(d, out, fmts):
    names, cache_sys = list(d["meta"]), [p for p in d["systems"] if p != "none"]
    rows = [(n, p) for n in names for p in cache_sys]
    fig, ax = plt.subplots(figsize=(5.6, 0.42 * len(rows) + 1.2))
    y = list(range(len(rows)))[::-1]
    lim = 0
    lo, hi = 0.0, 0.0
    for yi, (n, p) in zip(y, rows):
        r, nr = R(d, n, "main", p), R(d, n, "noreuse", p)
        if not r.get("tool_wait_none_s") or not nr:
            continue
        w0 = r["tool_wait_none_s"]
        cost = (nr["tool_wait_s"] - w0) / w0          # same cache path, reuse switched off
        net = (r["tool_wait_s"] - w0) / w0            # with reuse
        ax.barh(yi + 0.17, cost, 0.3, color=LIGHT[p], linewidth=0)
        ax.barh(yi - 0.17, net - cost, 0.3, left=cost, color=SYS[p][1], linewidth=0)
        ax.scatter([net], [yi - 0.17], marker="D", s=26, color=INK, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(f"net {100 * net:+.0f}%", (max(cost, net), yi), xytext=(12, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK, fontweight="bold" if p == "parallel" else "normal")
        lo, hi = min(lo, cost, net), max(hi, cost, net)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(y, [f"{n} · {SYS[p][0].replace(' (ours)', '')}" for n, p in rows], color=INK)
    for t, (n, p) in zip(ax.get_yticklabels(), rows):
        if p == "parallel":
            t.set_fontweight("bold")
    span = hi - lo or 1
    ax.set_xlim(lo - 0.05 * span, hi + 0.28 * span)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:+.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in tool wait vs no cache (0 = no cache)")
    ax.set_title("Where the time goes (measured costs)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#c2c2c2"), plt.Rectangle((0, 0), 1, 1, color=INK2),
               plt.Line2D([], [], marker="D", color=INK, linestyle="")]
    ax.legend(handles, ["Cache path with reuse off (locks, snapshots, overhead)",
                        "Effect of hits (incl. replaying skipped state)", "Net"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2 - 0.5 / len(rows)), ncol=1)
    fig.tight_layout()
    save(fig, out, "p3_cost_vs_benefit", fmts)


# ------------------------------------------------------------------ P4 latency sweep
def _break_even(xs, ys):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), list(zip(xs, ys))[1:]):
        if y0 is None or y1 is None:
            continue
        if y0 <= 1.0:
            return x0
        if y0 > 1.0 >= y1:
            f = (math.log(y0) - 0) / (math.log(y0) - math.log(y1)) if y1 > 0 else 0
            return math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
    return None


def p4(d, out, fmts):
    names, cache_sys, xs = list(d["meta"]), [p for p in d["systems"] if p != "none"], d["scales"]
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 2.9), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], names):
        ax.axhline(1.0, color=SYS["none"][1], linewidth=1.6)
        ax.text(xs[0], 1.0, " No cache", va="bottom", ha="left", fontsize=8.5, color=INK2)
        for p in cache_sys:
            ys = [rel_wait(d, n, "sweep", p, k) for k in xs]
            ax.plot(xs, ys, color=SYS[p][1], linewidth=2, marker="o", markersize=4.5, markeredgecolor="white")
            be = _break_even(xs, ys)
            if be is None and p == "parallel":
                ax.text(0.97, 0.94, f"ours: no break-even ≤ ×{xs[-1]:g}", transform=ax.transAxes, ha="right", va="top",
                        fontsize=8.5, color=SYS[p][1], fontweight="bold")
            if be is not None and p == "parallel":
                ax.annotate(f"breaks even ×{be:.0f}" if be >= 1.5 else "faster at ×1", (be, 1.0),
                            xytext=(0, -26), textcoords="offset points", ha="center", fontsize=8.5,
                            color=SYS[p][1], fontweight="bold",
                            arrowprops={"arrowstyle": "-", "color": SYS[p][1], "linewidth": 0.8})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs, [f"×{k:g}" for k in xs])
        ax.minorticks_off()
        ax.set_title(n)
        ax.set_xlabel("Tool latency multiplier")
    allv = [rel_wait(d, n, "sweep", p, k) for n in names for p in cache_sys for k in xs] + [1.0]
    allv = [v for v in allv if v]
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 50) if min(allv) / 1.2 <= t <= max(allv) * 1.2]
    axes[0][0].set_yticks(ticks, [f"{100 * t:g}%" for t in ticks])
    axes[0][0].set_ylim(min(allv) / 1.15, max(allv) * 1.15)
    axes[0][0].set_ylabel("Tool wait vs no cache")
    handles = [plt.Line2D([], [], color=SYS[p][1], linewidth=2, marker="o") for p in cache_sys]
    fig.legend(handles, [SYS[p][0] for p in cache_sys], loc="upper center", ncol=len(cache_sys), frameon=False,
               bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, "p4_latency_sweep", fmts)


# ------------------------------------------------------------------ P5 hits → time
STAGES = [("per_call_hit_rate", "Calls\nhit"), ("time_weighted_hit_rate", "Call time\nreused"),
          ("per_turn_full_hit_rate", "Turns\nfully hit"), ("tool_wait_saved_rate", "Tool wait\nsaved")]


def p5(d, out, fmts, preset="parallel"):
    names = list(d["meta"])
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    x = list(range(len(STAGES)))
    top = 0
    for i, n in enumerate(names):
        r = R(d, n, "ideal", preset)
        ys = [max(0.0, r.get(k) or 0.0) for k, _ in STAGES]
        ax.plot(x, ys, color=INK, linestyle=DS_STYLE[i % 4], linewidth=1.8, marker="o", markersize=5,
                markerfacecolor=SYS[preset][1], markeredgecolor="white")
        ax.annotate(n, (x[0], ys[0]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=INK)
        top = max(top, max(ys))
    ax.set_xticks(x, [s for _, s in STAGES])
    ax.set_xlim(-0.9, len(STAGES) - 0.7)
    ax.set_ylim(0, top * 1.15 + 0.002)
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_title(f"{SYS[preset][0]}: hits vs time saved (free path)")
    fig.tight_layout()
    save(fig, out, "p5_hits_vs_time", fmts)


# ------------------------------------------------------------------ numbers
def numbers(d) -> str:
    p = lambda v: "—" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    L = ["# Poster numbers (simulated replay of recorded cache-OFF trajectories)", "",
         f"Cost profile: {d.get('profile_name', '')} {d['profile']} · random-arrival seeds: {d['seeds']}", "",
         "| Dataset | Attempts | Calls | Multi-call turns | System | Per-call hit | Multi-call-turn hit | Full-turn hit | "
         "Tool wait vs none (measured) | Tool wait vs none (free path) | Path cost | Hit benefit | Break-even ×k |",
         "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, m in d["meta"].items():
        for s in d["systems"]:
            r, nr = R(d, n, "main", s), R(d, n, "noreuse", s)
            w0 = r.get("tool_wait_none_s")
            cost = (nr["tool_wait_s"] - w0) / w0 if nr and w0 else None
            gain = (nr["tool_wait_s"] - r["tool_wait_s"]) / w0 if nr and w0 else None
            be = _break_even(d["scales"], [rel_wait(d, n, "sweep", s, k) for k in d["scales"]]) if s != "none" else None
            L.append(f"| {n} | {m['trials']} | {m['calls']} | {p(m['multi_call_turn_share'])} | {SYS[s][0]} | "
                     f"{p(r.get('per_call_hit_rate')) if s != 'none' else '—'} | {p(r.get('multi_call_hit_rate')) if s != 'none' else '—'} | "
                     f"{p(r.get('per_turn_full_hit_rate')) if s != 'none' else '—'} | {p(rel_wait(d, n, 'main', s))} | "
                     f"{p(rel_wait(d, n, 'ideal', s))} | {p(cost)} | {p(gain)} | {'—' if be is None else f'×{be:.1f}'} |")
    L += ["", "Tool wait = sum over turns of the slowest call (parallel calls overlap). Path cost = same cache path with "
          "reuse switched off, minus no cache. Break-even = smallest tool-latency multiplier at which tool wait ≤ no cache.",
          "Hit rates are exact for the replayed trajectories; times use the cost profile and (for public traces) borrowed "
          "per-class latencies."]
    return "\n".join(L) + "\n"


def main() -> int:
    global WATERMARK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", default=[], help="NAME=dir[,dir...] (globs ok); repeatable, in display order")
    ap.add_argument("--out", type=Path, default=Path("results/replay/poster"))
    ap.add_argument("--profile", default="tmax8-mac", choices=sorted(PROFILES))
    ap.add_argument("--with-bashro", action="store_true", help="also show 'ours + read-only bash'")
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
        if not a.dataset:
            raise SystemExit("give at least one --dataset NAME=dir")
        systems = ["none", "tvcache_seq", "parallel"] + (["parallel_bashro"] if a.with_bashro else [])
        d = run(a.dataset, systems, dict(PROFILES[a.profile]), a.seeds,
                [float(x) for x in a.scales.split(",")], a.jobs)
        d["profile_name"] = a.profile
        dpath.write_text(json.dumps(d, indent=1) + "\n")
    fmts = [f for f in a.formats.split(",") if f]
    p1(d, a.out, fmts)
    p2(d, a.out, fmts)
    p3(d, a.out, fmts)
    p4(d, a.out, fmts)
    p5(d, a.out, fmts)
    (a.out / "poster_numbers.md").write_text(numbers(d))
    print(f"  poster_numbers.md → {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
