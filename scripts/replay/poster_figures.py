#!/usr/bin/env python3
"""Poster / paper figures for the simulated replay (WildClaw slices, optionally TMax-8 and DeepSWE).

  python scripts/replay/poster_figures.py results/replay/wildclaw-*/ --out results/replay/poster
  # add the recorded-workload rows to figure 1 and the live-validation figure:
  python scripts/replay/poster_figures.py results/replay/wildclaw-*/ --out results/replay/poster \
      --extra "TMax-8 · Pi (Qwen 27B)=results/replay/tmax8-none" --extra "DeepSWE · Pi (Qwen 27B)=results/replay/A1" \
      --validation "Exp B=<dir>/check_vs_live.tvcache_seq.json" --validation "Exp C=<dir>/check_vs_live.design_a.json"

--style poster (default): large type, one idea per figure, sized to be placed ~12–15 in wide on a poster.
--style paper: compact, two-column widths.

Per slice dir it reads characterization.json, sim/summary.json (run with --ablations), sim_ideal/summary.json
(free cache path) and regime/regime.json (latency scaling sweep). Writes PDF + PNG:
  fig1_parallel_frequency   how often agents emit >1 tool call per turn
  fig2_design_ladder        hit rate: Exp C → parallel → +read-only bash, vs the stateless bound
  fig3_ablation             what each design choice buys (hit-rate change vs the parallel design)
  fig4_hits_vs_time         calls hit → call time reused → turns fully hit → tool wait saved (free cache path)
  fig5_latency_whatif       tool wait saved as tool latency grows, with the measured gateway overheads
  fig6_validation           simulator vs live gateway hit counts (only with --validation)
  poster_numbers.md         every number quoted on the poster, from the same files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
DESIGN = {  # ordered designs → ordinal blue ramp + distinct marker shapes (print / colour-blind safe)
    "design_a": ("Exp C (TVCache, per-call)", "#84b9f3", "o"),
    "parallel": ("Parallel (turn-set keys + coalescing)", "#257de0", "s"),
    "parallel_bashro": ("Parallel + read-only bash", "#0f4a96", "D"),
}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

SLICES = {  # label → [(group, row name)]
    "wildclaw-kimi31-dsh": [("Same model: Kimi K3.1 Pro", "DeepSeek harness"), ("Same harness: DeepSeek", "Kimi K3.1 Pro")],
    "wildclaw-kimi31-opencode": [("Same model: Kimi K3.1 Pro", "OpenCode")],
    "wildclaw-kimi31-claudecode": [("Same model: Kimi K3.1 Pro", "Claude Code")],
    "wildclaw-kimi31-openclaw": [("Same model: Kimi K3.1 Pro", "OpenClaw")],
    "wildclaw-kimi31-codex": [("Same model: Kimi K3.1 Pro", "Codex (control)")],
    "wildclaw-kimi3-dsh": [("Same harness: DeepSeek", "Kimi K3")],
    "wildclaw-glm53-dsh": [("Same harness: DeepSeek", "GLM-5.3-Flash")],
    "wildclaw-dsv41-dsh": [("Same harness: DeepSeek", "DeepSeek-V4.1-Flash")],
}
GROUP_ORDER = ["Same model: Kimi K3.1 Pro", "Same harness: DeepSeek", "Other slices"]
SHORT = {
    "wildclaw-kimi31-dsh": "Kimi K3.1 Pro · DeepSeek", "wildclaw-kimi31-opencode": "Kimi K3.1 Pro · OpenCode",
    "wildclaw-kimi31-claudecode": "Kimi K3.1 Pro · Claude Code", "wildclaw-kimi31-openclaw": "Kimi K3.1 Pro · OpenClaw",
    "wildclaw-kimi31-codex": "Kimi K3.1 Pro · Codex", "wildclaw-kimi3-dsh": "Kimi K3 · DeepSeek",
    "wildclaw-glm53-dsh": "GLM-5.3-Flash · DeepSeek", "wildclaw-dsv41-dsh": "DeepSeek-V4.1-Flash · DeepSeek",
}
FUNNEL_DEFAULT = ["wildclaw-kimi31-dsh", "wildclaw-kimi31-opencode", "wildclaw-kimi3-dsh", "wildclaw-kimi31-claudecode"]
ABLATION_ROWS = [  # (config in sim/summary.json, what changes relative to the parallel design)
    ("A3:bash_readonly", "+ read-only bash does not change state"),
    ("A2:arrival_order", "Keys follow arrival order (not turn set)"),
    ("A3:no_coalesce", "No in-flight coalescing"),
    ("A1:whole_turn", "Whole-turn entries only"),
    ("A1:per_call", "Per-call entries only"),
    ("A2:raw_args", "Raw arguments (no canonicalisation)"),
    ("A3:all_mutate", "Every call treated as state-changing"),
]
PCT = FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
S = {"k": 1.0, "w": 7.0, "poster": False}  # type scale, base figure width (in), mode


def fs(pt: float) -> float:
    return pt * S["k"]


def style(mode: str) -> None:
    S.update({"k": 1.75, "w": 10.0, "poster": True} if mode == "poster" else {"k": 1.0, "w": 7.0, "poster": False})
    k = S["k"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9 * k, "axes.titlesize": 10.5 * k, "axes.labelsize": 9 * k, "xtick.labelsize": 8.5 * k,
        "ytick.labelsize": 8.5 * k, "legend.fontsize": 8.5 * k, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6 * k ** 0.5, "axes.linewidth": 0.8 * k ** 0.5,
        "axes.axisbelow": True, "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.titlepad": 8 * k,
    })


def lw(x: float) -> float:
    return x * S["k"] ** 0.7


def ms(x: float) -> float:  # scatter area
    return x * S["k"] ** 1.6


# ---------------------------------------------------------------- data
def jload(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def load(d: Path, label: str | None = None) -> dict:
    sim, ideal, reg = jload(d / "sim" / "summary.json"), jload(d / "sim_ideal" / "summary.json"), jload(d / "regime" / "regime.json")
    lab = label or d.name.rstrip("/")
    return {"label": lab, "dir": d, "ch": jload(d / "characterization.json") or {},
            "sim": (sim or {}).get("summaries", {}), "ideal": (ideal or {}).get("summaries", {}), "regime": reg or {}}


def g(s: dict, cfg: str, key: str, multi: bool = False):
    v = s.get(cfg) or {}
    if multi:
        v = v.get("multi_call") or {}
    return v.get(key)


def name(lab: str) -> str:
    return SHORT.get(lab, lab)


def rows_for(slices: dict) -> list[tuple[str, str | None, str]]:
    by_group: dict[str, list] = {k: [] for k in GROUP_ORDER}
    for lab in slices:
        for grp, nm in SLICES.get(lab, [("Other slices", lab)]):
            by_group[grp].append((lab, nm))
    order = {lab: i for i, lab in enumerate(SLICES)}
    out = []
    for grp in GROUP_ORDER:
        items = sorted(by_group[grp], key=lambda x: order.get(x[0], 99))
        if items:
            out.append((grp, None, grp))
            out += [(grp, lab, nm) for lab, nm in items]
    return out


def save(fig, out: Path, stem: str, fmts: list[str]) -> None:
    for f in fmts:
        fig.savefig(out / f"{stem}.{f}")
    plt.close(fig)
    print(f"  {stem}.{{{','.join(fmts)}}}")


def legend_handles(include_bound: bool = True):
    h = [plt.Line2D([], [], marker=mk, color=c, linestyle="", markersize=7 * S["k"] ** 0.8, markeredgecolor="white",
                    label=lab) for lab, c, mk in DESIGN.values()]
    if include_bound:
        h.append(plt.Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=lw(1.3),
                            linestyle="", markersize=7 * S["k"] ** 0.8, label="Stateless bound"))
    return h


# ---------------------------------------------------------------- 1 frequency
def fig_frequency(slices: dict, extra: dict, out: Path, fmts: list[str]) -> None:
    pool = {**{l: s for l, s in slices.items() if s["ch"].get("parallel_turn_fraction") is not None},
            **{l: s for l, s in extra.items() if s["ch"].get("parallel_turn_fraction") is not None}}
    if not pool:
        print("  (skip fig1: no characterization.json)")
        return
    labs = sorted(pool, key=lambda l: pool[l]["ch"]["parallel_turn_fraction"])
    vals = [pool[l]["ch"]["parallel_turn_fraction"] for l in labs]
    fig, ax = plt.subplots(figsize=(S["w"] * 0.62, 0.42 * S["k"] * len(labs) + 1.2 * S["k"]))
    y = list(range(len(labs)))
    cols = [AXIS if l in extra else DESIGN["parallel"][1] for l in labs]
    ax.barh(y, vals, height=0.64, color=cols, linewidth=0)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.015, yi, f"{100 * v:.1f}%", va="center", fontsize=fs(8.5), color=INK)
    ax.set_yticks(y, [name(l) for l in labs])
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Turns with more than one tool call")
    ax.set_title("How often agents call tools in parallel")
    if extra:
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=DESIGN["parallel"][1], label="Public traces (WildClaw)"),
                           plt.Rectangle((0, 0), 1, 1, color=AXIS, label="Our recorded runs")],
                  frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out, "fig1_parallel_frequency", fmts)


# ---------------------------------------------------------------- 2 ladder
def fig_ladder(slices: dict, out: Path, fmts: list[str]) -> None:
    rows = rows_for(slices)
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(S["w"] * 1.05, 0.30 * S["k"] * n + 1.5 * S["k"]), sharey=True)
    ypos = list(range(n))[::-1]
    for ax, multi, title in ((axes[0], False, "All tool calls"), (axes[1], True, "Calls in multi-call turns")):
        xmax = 0.0
        for (_, lab, _), yv in zip(rows, ypos):
            if lab is None:
                ax.axhspan(yv - 0.5, yv + 0.5, color=BAND, zorder=0, linewidth=0)
                continue
            s = slices[lab]["sim"]
            pts = [(c, g(s, c, "per_call_hit_rate", multi)) for c in DESIGN]
            pts = [(c, v) for c, v in pts if v is not None]
            bound = g(s, "stateless", "per_call_hit_rate", multi)
            xs = [v for _, v in pts] + ([bound] if bound is not None else [])
            if xs:
                ax.plot([min(xs), max(xs)], [yv, yv], color=AXIS, linewidth=lw(1.3), zorder=1, solid_capstyle="round")
            if bound is not None:
                ax.scatter([bound], [yv], s=ms(44), marker="o", facecolors="white", edgecolors=INK2,
                           linewidths=lw(1.3), zorder=2)
            for c, v in pts:
                _, col, mk = DESIGN[c]
                ax.scatter([v], [yv], s=ms(40 if mk != "D" else 32), marker=mk, color=col, edgecolors="white",
                           linewidths=lw(1.0), zorder=3)
            xmax = max([xmax] + xs)
        ax.set_xlim(-0.005, xmax * 1.1 + 0.01)
        ax.xaxis.set_major_formatter(PCT)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ypos, [nm for _, _, nm in rows])
    for t, (_, lab, _) in zip(axes[0].get_yticklabels(), rows):
        if lab is None:
            t.set_fontweight("bold")
            t.set_color(INK2)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.58, 1.0),
               handletextpad=0.3, columnspacing=1.2)
    fig.supxlabel("Hit rate (share of calls served from the cache)", fontsize=fs(9), color=INK2, x=0.6)
    fig.tight_layout(rect=(0, 0, 1, 0.91 if S["poster"] else 0.93))
    save(fig, out, "fig2_design_ladder", fmts)


# ---------------------------------------------------------------- 3 ablation
def fig_ablation(slices: dict, out: Path, fmts: list[str]) -> None:
    labs = [l for l in slices if slices[l]["sim"].get("parallel") and any(slices[l]["sim"].get(a) for a, _ in ABLATION_ROWS)]
    rows = [(a, t) for a, t in ABLATION_ROWS if any(slices[l]["sim"].get(a) for l in labs)]
    if not rows:
        print("  (skip fig3: run simulate.py with --ablations)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(S["w"] * 1.05, 0.36 * S["k"] * len(rows) + 1.6 * S["k"]), sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, multi, title in ((axes[0], False, "All tool calls"), (axes[1], True, "Calls in multi-call turns")):
        lo = hi = 0.0
        for (a, _), yv in zip(rows, y):
            ds = []
            for l in labs:
                base, v = g(slices[l]["sim"], "parallel", "per_call_hit_rate", multi), g(slices[l]["sim"], a, "per_call_hit_rate", multi)
                if base is not None and v is not None:
                    ds.append(v - base)
            if not ds:
                continue
            ax.scatter(ds, [yv] * len(ds), s=ms(22), color=AXIS, edgecolors="white", linewidths=lw(0.6), zorder=2)
            m = sum(ds) / len(ds)
            col = DESIGN["parallel_bashro"][1] if m > 0 else "#ec4647"
            ax.plot([0, m], [yv, yv], color=col, linewidth=lw(3.2), solid_capstyle="round", zorder=3)
            ax.scatter([m], [yv], s=ms(46), color=col, edgecolors="white", linewidths=lw(1.0), zorder=4)
            lo, hi = min([lo, m] + ds), max([hi, m] + ds)
        ax.axvline(0, color=INK2, linewidth=lw(0.9), zorder=1)
        pad = 0.08 * (hi - lo or 0.01)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:+.0f} pt" if abs(v) > 1e-9 else "0"))
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [t for _, t in rows])
    handles = [plt.Line2D([], [], marker="o", color=AXIS, linestyle="", markersize=6 * S["k"] ** 0.8, label="One slice"),
               plt.Line2D([], [], marker="o", color=DESIGN["parallel_bashro"][1], linewidth=lw(3), markersize=7 * S["k"] ** 0.8,
                          label="Mean: helps"),
               plt.Line2D([], [], marker="o", color="#ec4647", linewidth=lw(3), markersize=7 * S["k"] ** 0.8, label="Mean: hurts")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.62, 1.0))
    fig.supxlabel("Change in hit rate vs the parallel design (percentage points)", fontsize=fs(9), color=INK2, x=0.62)
    fig.tight_layout(rect=(0, 0, 1, 0.955 if S["poster"] else 0.96))
    save(fig, out, "fig3_ablation", fmts)


# ---------------------------------------------------------------- 4 hits vs time
STAGES = [("per_call_hit_rate", "Calls\nhit"), ("time_weighted_hit_rate", "Call time\nreused"),
          ("per_turn_full_hit_rate", "Turns\nfully hit"), ("tool_wait_saved_rate", "Tool wait\nsaved")]


def fig_hits_vs_time(slices: dict, out: Path, fmts: list[str], pick: list[str]) -> None:
    labs = [l for l in pick if l in slices and slices[l]["ideal"].get("parallel_bashro")]
    if not labs:
        print("  (skip fig4: no sim_ideal/summary.json)")
        return
    fig, ax = plt.subplots(figsize=(S["w"] * 0.8, S["w"] * 0.5))
    x = list(range(len(STAGES)))
    ys = {}
    for i, l in enumerate(labs):
        s = slices[l]["ideal"]["parallel_bashro"]
        ys[l] = [s.get(k) or 0.0 for k, _ in STAGES]
        ax.plot(x, ys[l], color=CATEGORICAL[i], linewidth=lw(2), marker="o", markersize=5.5 * S["k"] ** 0.8,
                markeredgecolor="white", markeredgewidth=lw(1.1), zorder=3)
    top = max(ys[l][0] for l in labs) or 1.0
    starts = sorted(((ys[l][0], l, i) for i, l in enumerate(labs)), reverse=True)
    gap, placed = 0.085 * top, []
    for v, l, i in starts:
        yl = v if not placed or placed[-1] - v >= gap else placed[-1] - gap
        placed.append(yl)
        ax.text(-0.12, yl, f"{name(l)}  {100 * ys[l][0]:.1f}%", ha="right", va="center", fontsize=fs(8.5), color=INK)
        ax.plot([-0.1, -0.02], [yl, v], color=CATEGORICAL[i], linewidth=lw(1), zorder=2)
    last = max(ys[l][-1] for l in labs)
    ax.annotate(f"≤ {100 * last:.1f}%\nof tool wait", (x[-1], last), xytext=(x[-1], 0.42 * top), fontsize=fs(9),
                color=INK, fontweight="bold", ha="center", va="bottom",
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": lw(0.8), "shrinkB": 5})
    ax.set_xticks(x, [lab for _, lab in STAGES])
    ax.set_xlim(-0.05, len(STAGES) - 0.7)
    ax.set_ylim(0, top * 1.12)
    ax.yaxis.set_major_formatter(PCT)
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Hits do not become time saved (free cache path)", loc="right")
    fig.tight_layout()
    save(fig, out, "fig4_hits_vs_time", fmts)


# ---------------------------------------------------------------- 5 latency what-if
def fig_whatif(slices: dict, out: Path, fmts: list[str], pick: list[str]) -> None:
    labs = [l for l in pick if l in slices and slices[l]["regime"].get("scale_sweep")][:2]
    if not labs:
        print("  (skip fig5: no regime/regime.json with scale_sweep)")
        return
    fig, axes = plt.subplots(1, len(labs), figsize=(S["w"] * (0.55 * len(labs) + 0.1), S["w"] * 0.45), sharey=True,
                             squeeze=False)
    lo, hi = 0.0, 0.0
    for ax, l in zip(axes[0], labs):
        sweep = slices[l]["regime"]["scale_sweep"]
        for c, (lab, col, mk) in DESIGN.items():
            pts = sorted((r["scale"], r["tool_wait_saved_rate"]) for r in sweep if r["preset"] == c and r["tool_wait_saved_rate"] is not None)
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=lw(2), marker=mk,
                    markersize=6 * S["k"] ** 0.8, markeredgecolor="white", markeredgewidth=lw(1), label=lab, zorder=3)
            lo, hi = min([lo] + [p[1] for p in pts]), max([hi] + [p[1] for p in pts])
        ax.axhline(0, color=INK2, linewidth=lw(0.9), zorder=1)
        ax.set_xscale("log")
        ks = sorted({r["scale"] for r in sweep})
        ax.set_xticks(ks, [f"{k:g}×" for k in ks])
        ax.minorticks_off()
        ax.set_title(name(l), fontsize=fs(9.5))
        ax.grid(axis="x", visible=False)
    clip = max(lo, -0.5)  # very negative points at 1× would flatten the interesting part
    axes[0][0].set_ylim(clip - 0.03, hi + 0.05)
    for ax in axes[0]:
        for line in ax.get_lines():
            for xv, yv in zip(line.get_xdata(), line.get_ydata()):
                if yv < clip - 0.03:
                    ax.scatter([xv], [clip - 0.03], marker="v", s=ms(30), color=line.get_color(), zorder=4, clip_on=False)
                    ax.annotate(f"{100 * yv:.0f}%", (xv, clip - 0.03), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=fs(7.5), color=line.get_color())
    axes[0][0].yaxis.set_major_formatter(PCT)
    axes[0][0].set_ylabel("Tool wait saved vs no cache")
    fig.supxlabel("Tool latency, multiple of recorded (gateway overhead and snapshot cost fixed)", fontsize=fs(9),
                  color=INK2)
    fig.legend(handles=legend_handles(False), loc="upper center", ncol=3 if not S["poster"] else 2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.84 if S["poster"] else 0.88))
    save(fig, out, "fig5_latency_whatif", fmts)


# ---------------------------------------------------------------- 6 validation
def fig_validation(items: list[tuple[str, dict]], out: Path, fmts: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(S["w"] * 0.6, 0.6 * S["k"] * len(items) + 1.3 * S["k"]))
    for yi, (nm, d) in enumerate(items[::-1]):
        ra = d.get("random_arrival") or {}
        if ra:
            ax.plot([ra["p5"], ra["p95"]], [yi, yi], color=DESIGN["parallel"][1], linewidth=lw(7), alpha=0.35,
                    solid_capstyle="round", zorder=1)
            ax.scatter([ra["mean_sim_reused"]], [yi], marker="o", s=ms(44), color=DESIGN["parallel"][1],
                       edgecolors="white", linewidths=lw(1), zorder=3)
        ax.scatter([d["live_reused"]], [yi], marker="D", s=ms(40), color=INK, edgecolors="white", linewidths=lw(1), zorder=4)
    ax.set_yticks(range(len(items)), [n for n, _ in items[::-1]])
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.set_xlabel("Calls served from the cache (count)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Simulator vs live gateway (TMax-8)")
    handles = [plt.Line2D([], [], marker="D", color=INK, linestyle="", markersize=6 * S["k"] ** 0.8, label="Live"),
               plt.Line2D([], [], marker="o", color=DESIGN["parallel"][1], linestyle="", markersize=6 * S["k"] ** 0.8,
                          label="Simulated (mean, 5–95% over arrival orders)")]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=1)
    fig.tight_layout()
    save(fig, out, "fig6_validation", fmts)


# ---------------------------------------------------------------- numbers
def numbers(slices: dict, extra: dict, val: list[tuple[str, dict]]) -> str:
    p = lambda v: "—" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    L = ["# Poster numbers (computed from the replay outputs)", ""]
    fr = {l: s["ch"].get("parallel_turn_fraction") for l, s in {**slices, **extra}.items()}
    fr = {l: v for l, v in fr.items() if v is not None}
    if fr:
        lo, hi = min(fr, key=fr.get), max(fr, key=fr.get)
        L.append(f"- Multi-call turns: {p(fr[lo])} ({name(lo)}) to {p(fr[hi])} ({name(hi)}).")
    ok = []
    for s in slices.values():
        v = [g(s["sim"], c, "per_call_hit_rate") for c in DESIGN]
        if None not in v:
            ok.append(v[0] <= v[1] + 1e-9 and v[1] <= v[2] + 1e-9)
    L.append(f"- Ordering Exp C ≤ parallel ≤ +read-only bash holds on {sum(ok)}/{len(ok)} slices.")
    cap = {l: g(s["sim"], "parallel_bashro", "per_call_hit_rate") / g(s["sim"], "stateless", "per_call_hit_rate")
           for l, s in slices.items() if g(s["sim"], "stateless", "per_call_hit_rate") and g(s["sim"], "parallel_bashro", "per_call_hit_rate")}
    if cap:
        zero = [name(l) for l, s in slices.items() if not g(s["sim"], "parallel_bashro", "per_call_hit_rate")]
        L.append(f"- Best design captures {min(cap.values()):.0%}–{max(cap.values()):.0%} of the stateless bound"
                 + (f" (0% on {', '.join(zero)})." if zero else "."))
    for a, t in ABLATION_ROWS:
        ds = [g(s["sim"], a, "per_call_hit_rate") - g(s["sim"], "parallel", "per_call_hit_rate") for s in slices.values()
              if g(s["sim"], a, "per_call_hit_rate") is not None and g(s["sim"], "parallel", "per_call_hit_rate") is not None]
        dm = [g(s["sim"], a, "per_call_hit_rate", True) - g(s["sim"], "parallel", "per_call_hit_rate", True) for s in slices.values()
              if g(s["sim"], a, "per_call_hit_rate", True) is not None and g(s["sim"], "parallel", "per_call_hit_rate", True) is not None]
        if ds:
            L.append(f"- Ablation '{t}': mean {100 * sum(ds) / len(ds):+.1f} pt on all calls"
                     + (f", {100 * sum(dm) / len(dm):+.1f} pt on multi-call turns" if dm else "") + f" ({len(ds)} slices).")
    saved = {l: g(s["ideal"], "parallel_bashro", "tool_wait_saved_rate") for l, s in slices.items()}
    saved = {l: v for l, v in saved.items() if v is not None}
    if saved:
        m = max(saved, key=saved.get)
        L.append(f"- Free cache path: tool wait saved ≤ {p(saved[m])} on every slice (max: {name(m)}).")
    for l, s in slices.items():
        be = (s["regime"].get("break_even_scale") or {}).get("parallel_bashro")
        if s["regime"].get("scale_sweep"):
            L.append(f"- {name(l)}: parallel_bashro reaches the {s['regime'].get('target', 0.05) if 'target' in s['regime'] else 0.05:.0%} saved target at "
                     + (f"{be:.1f}× recorded tool latency." if be else "no scale in the sweep."))
    L += ["", "| Slice | Multi-call turns | Exp C | Parallel | +RO bash | Bound | Multi-call turns: Exp C → +RO bash "
          "| Call time reused | Turns fully hit | Saved (free path) |", "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    seen = set()
    for _, lab, _ in rows_for(slices):
        if lab is None or lab in seen:
            continue
        seen.add(lab)
        s, i = slices[lab]["sim"], slices[lab]["ideal"]
        L.append(f"| {name(lab)} | {p(slices[lab]['ch'].get('parallel_turn_fraction'))} | "
                 + " | ".join(p(g(s, c, "per_call_hit_rate")) for c in (*DESIGN, "stateless"))
                 + f" | {p(g(s, 'design_a', 'per_call_hit_rate', True))} → {p(g(s, 'parallel_bashro', 'per_call_hit_rate', True))}"
                 + f" | {p(g(i, 'parallel_bashro', 'time_weighted_hit_rate'))} | {p(g(i, 'parallel_bashro', 'per_turn_full_hit_rate'))}"
                 + f" | {p(g(i, 'parallel_bashro', 'tool_wait_saved_rate'))} |")
    if val:
        L += ["", "| Live run | Live hits | Simulated (random arrival) mean [5–95%] | Live inside interval |", "|---|---:|---|---|"]
        for nm, d in val:
            ra = d.get("random_arrival") or {}
            L.append(f"| {nm} | {d['live_reused']} | {ra.get('mean_sim_reused', 0):.1f} [{ra.get('p5')}–{ra.get('p95')}] "
                     f"| {'yes' if ra.get('live_within_90pct') else 'no'} |")
    L += ["", "Hit rates come straight from replaying recorded trajectories. Time numbers on public traces use TMax-8 "
          "latencies borrowed per command class and are estimates."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slices", nargs="+", type=Path, help="slice dirs (each with sim/summary.json)")
    ap.add_argument("--out", type=Path, default=Path("results/replay/poster"))
    ap.add_argument("--style", choices=("poster", "paper"), default="poster")
    ap.add_argument("--extra", action="append", default=[], help="NAME=dir of a recorded workload for figure 1 (repeatable)")
    ap.add_argument("--validation", action="append", default=[], help="NAME=check_vs_live.<preset>.json (repeatable)")
    ap.add_argument("--funnel", default=",".join(FUNNEL_DEFAULT), help="≤4 slice labels for figure 4")
    ap.add_argument("--whatif", default="wildclaw-kimi31-dsh,wildclaw-kimi31-opencode", help="≤2 slice labels for figure 5")
    ap.add_argument("--formats", default="pdf,png")
    a = ap.parse_args()
    style(a.style)
    slices = {}
    for d in a.slices:
        if (d / "sim" / "summary.json").exists():
            s = load(d)
            slices[s["label"]] = s
        else:
            print(f"  skip {d}: no sim/summary.json")
    if not slices:
        raise SystemExit("no slice dirs with sim/summary.json")
    extra = {}
    for e in a.extra:
        nm, _, path = e.partition("=")
        extra[nm] = load(Path(path), nm)
    val = []
    for v in a.validation:
        nm, _, path = v.partition("=")
        val.append((nm, json.loads(Path(path).read_text())))
    a.out.mkdir(parents=True, exist_ok=True)
    fmts = [f.strip() for f in a.formats.split(",") if f.strip()]
    print(f"{len(slices)} slices → {a.out} ({a.style})")
    fig_frequency(slices, extra, a.out, fmts)
    fig_ladder(slices, a.out, fmts)
    fig_ablation(slices, a.out, fmts)
    fig_hits_vs_time(slices, a.out, fmts, [x.strip() for x in a.funnel.split(",") if x.strip()][:4])
    fig_whatif(slices, a.out, fmts, [x.strip() for x in a.whatif.split(",") if x.strip()])
    if val:
        fig_validation(val, a.out, fmts)
    (a.out / "poster_numbers.md").write_text(numbers(slices, extra, val))
    print("  poster_numbers.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
