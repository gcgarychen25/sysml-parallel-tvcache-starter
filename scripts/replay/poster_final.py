#!/usr/bin/env python3
"""The two poster figures for the simulated replay (WildClawBench), drawn from poster_experiments.py output.

  python scripts/replay/poster_final.py results/replay/poster/data.json --out results/replay/poster

  fig_reuse    How often each cache reuses a result: share of tool calls, and of whole turns, served from cache.
  fig_latency  Tool waiting time relative to no cache (×, lower is better): with measured cache costs and with
               a free (zero-overhead) cache.
No simulation is run; everything comes from data.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
COLOR = {"none": "#9c9c9c", "tvcache_seq": "#f47230", "parallel": "#257de0"}
LABEL = {"none": "No cache", "tvcache_seq": "TVCache", "parallel": "Parallel TVCache (ours)"}
ALL = "All WildClaw"
# rows: (slice label or ALL or None for a group header, text)
ROWS = [
    (ALL, "All 8 slices"),
    (None, "Kimi K3.1 Pro, by agent harness"),
    ("wildclaw-kimi31-dsh", "DeepSeek"),
    ("wildclaw-kimi31-opencode", "OpenCode"),
    ("wildclaw-kimi31-claudecode", "Claude Code"),
    ("wildclaw-kimi31-openclaw", "OpenClaw"),
    ("wildclaw-kimi31-codex", "Codex"),
    (None, "DeepSeek harness, by model"),
    ("wildclaw-kimi3-dsh", "Kimi K3"),
    ("wildclaw-glm53-dsh", "GLM-5.3-Flash"),
    ("wildclaw-dsv41-dsh", "DeepSeek-V4.1-Flash"),
]


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11,
        "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK,
    })


def R(d, ds, kind, p):
    return ((d["results"].get(ds, {}).get(kind, {}).get(p, {})) or {}).get("1.0") or {}


def rel(d, ds, kind, p):
    r = R(d, ds, kind, p)
    return r["tool_wait_s"] / r["tool_wait_none_s"] if r.get("tool_wait_none_s") else None


def save(fig, out: Path, name: str, fmts) -> None:
    for f in fmts:
        fig.savefig(out / f"{name}.{f}")
    plt.close(fig)
    print(f"  {out / name}.{{{','.join(fmts)}}}")


# ------------------------------------------------------------------ figure 1: reuse
def fig_reuse(d, out, fmts):
    rows = [(k, t) for k, t in ROWS if k is None or k == ALL or k in d["results"]]
    systems = ["tvcache_seq", "parallel"]
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.4 * n + 1.5), sharey=True)
    y = list(range(n))[::-1]
    h = 0.36
    panels = (("per_call_hit_rate", "Tool calls served from cache"),
              ("per_turn_full_hit_rate", "Turns served entirely from cache"))
    for ax, (metric, title) in zip(axes, panels):
        top = 0.0
        for yi, (k, _) in zip(y, rows):
            if k is None:
                continue
            for j, p in enumerate(systems):
                v = R(d, k, "main", p).get(metric) or 0.0
                yy = yi + (h / 2 if j == 0 else -h / 2)
                ax.barh(yy, v, h * 0.92, color=COLOR[p], linewidth=0)
                ax.text(v, yy, f" {100 * v:.1f}%" if v >= 0.0005 else " 0%", va="center", fontsize=9,
                        color=INK, fontweight="bold" if k == ALL else "normal")
                top = max(top, v)
        ax.set_xlim(0, top * 1.2)
        step = 0.01 if top < 0.05 else 0.02
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.axhspan(y[0] - 0.5, y[0] + 0.5, color=BAND, zorder=0, linewidth=0)
    axes[0].set_yticks(y, [t for _, t in rows])
    for lab, (k, _) in zip(axes[0].get_yticklabels(), rows):
        if k is None:
            lab.set_color(INK2)
            lab.set_fontstyle("italic")
        elif k == ALL:
            lab.set_fontweight("bold")
    for yi, (k, _) in zip(y, rows):  # thin rule above each group header
        if k is None:
            for ax in axes:
                ax.axhline(yi + 0.5, color=AXIS, linewidth=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[p]) for p in systems]
    fig.legend(handles, [LABEL[p] for p in systems], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.55, 1.02))
    fig.supxlabel("Higher is better", fontsize=10, color=INK2, x=0.6)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig_reuse", fmts)


# ------------------------------------------------------------------ figure 2: latency
def fig_latency(d, out, fmts):
    systems = ["none", "tvcache_seq", "parallel"]
    groups = (("main", "With measured cache costs"), ("ideal", "If the cache were free"))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    vals = {}
    for ax, (kind, title) in zip(axes, groups):
        xs = list(range(len(systems)))
        for x, p in zip(xs, systems):
            v = 1.0 if p == "none" else rel(d, ALL, kind, p)
            vals[(kind, p)] = v
            ax.bar(x, v, 0.62, color=COLOR[p], linewidth=0)
            ax.text(x, v, f"{v:.1f}×", ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
        ax.axhline(1.0, color=INK2, linewidth=0.9, linestyle="--", zorder=0)
        ax.set_xticks(xs, ["No cache", "TVCache", "Ours"])
        ax.tick_params(axis="x", length=0, labelsize=11, colors=INK)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    top = max(vals.values())
    for ax in axes:
        ax.set_ylim(0, top * 1.3)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    axes[0].set_ylabel("Tool waiting time\n(× no cache, lower is better)")
    # callouts: the comparison that matters in each panel
    t, o = vals[("main", "tvcache_seq")], vals[("main", "parallel")]
    axes[0].annotate("", xy=(1.9, o * 1.2), xytext=(1.36, t * 0.97),
                     arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 1.2,
                                 "connectionstyle": "arc3,rad=-0.25"})
    axes[0].text(1.72, (t + o) / 2 * 1.32, f"{t / o:.1f}× less\nwaiting", ha="left", va="center", fontsize=10.5,
                 fontweight="bold", color=COLOR["parallel"])
    ti = vals[("ideal", "tvcache_seq")]
    axes[1].text(1, ti + top * 0.12, "global lock\nstill queues calls", ha="center", va="bottom", fontsize=9.5,
                 color=INK2)
    axes[1].text(2, vals[("ideal", "parallel")] + top * 0.12, "same as\nno cache", ha="center", va="bottom",
                 fontsize=9.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig_latency", fmts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, nargs="?", default=Path("results/replay/poster/data.json"))
    ap.add_argument("--out", type=Path, default=None, help="default: the data.json folder")
    ap.add_argument("--formats", default="pdf,png")
    a = ap.parse_args()
    d = json.loads(a.data.read_text())
    out = a.out or a.data.parent
    out.mkdir(parents=True, exist_ok=True)
    style()
    fmts = [f for f in a.formats.split(",") if f]
    fig_reuse(d, out, fmts)
    fig_latency(d, out, fmts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
