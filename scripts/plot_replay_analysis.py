#!/usr/bin/env python3
"""Poster figures from `python -m parallel_tvcache.replay.analysis --json ...`.

  python scripts/plot_replay_analysis.py analysis.json --out figures/ \
      --label char-setup-10t-k5="DeepSWE, 8 turns" \
      --label char-setup-10t-ctx256k-t100="DeepSWE, 100 turns"

Writes fig_reuse_by_turn.png, fig_reuse_vs_rollouts.png, fig_reuse_safety.png
(300 dpi, light background, for print).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-2, status critical, chrome.
SERIES = ["#257de0", "#f47230"]
CRITICAL = "#dc3c3d"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.axisbelow": True,
})


def fig_by_turn(data, labels, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    turns = sorted({b["label"] for d in data for b in d["by_turn"]},
                   key=lambda s: int(s.rstrip("+")))
    n, width = len(data), 0.8 / len(data)
    for i, d in enumerate(data):
        vals = {b["label"]: b["reuse_%"] for b in d["by_turn"]}
        xs = [t + (i - (n - 1) / 2) * width for t in range(len(turns))]
        ys = [vals.get(t, 0.0) for t in turns]
        ax.bar(xs, ys, width=width - 0.04, color=SERIES[i], label=labels[d["dataset"]],
               edgecolor="white", linewidth=1)
        ax.annotate(f"{ys[0]:.0f}%", (xs[0], ys[0]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(turns)), turns)
    ax.set_xlabel("Tool turn within a rollout")
    ax.set_ylabel("Calls reused by Design A (%)")
    ax.set_ylim(0, max(b["reuse_%"] for d in data for b in d["by_turn"]) * 1.2)
    ax.set_title("Reuse happens almost only in the first turn")
    ax.legend(loc="upper right")
    fig.savefig(out)
    plt.close(fig)


def fig_vs_k(data, labels, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, d in enumerate(data):
        ks = [r["k"] for r in d["vs_k"]]
        ys = [r["first_turn_reuse_%"] for r in d["vs_k"]]
        ax.plot(ks, ys, color=SERIES[i], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=labels[d["dataset"]])
        ax.annotate(f"{ys[-1]:.0f}%", (ks[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_xticks(ks)
    ax.set_xlabel("Concurrent rollouts per task (k)")
    ax.set_ylabel("First-turn calls reused (%)")
    ax.set_ylim(0, None)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.set_xlim(0.8, max(ks) + 0.6)
    ax.set_title("More concurrent rollouts, more first-turn reuse")
    ax.legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def fig_safety(d, label, out):
    rows = {r["design"]: r for r in d["safety"]}
    order = [("ceiling_history_free", "Ignore history\n(unsafe ceiling)"), ("design_a", "Design A")]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for y, (key, name) in enumerate(order):
        r = rows[key]
        wrong = r["wrong_content"]
        ok = r["reused_calls"] - wrong
        ax.barh(y, ok, color=SERIES[0], height=0.55, edgecolor="white", linewidth=1,
                label="Same content as a real run" if y == 0 else None)
        ax.barh(y, wrong, left=ok, color=CRITICAL, height=0.55, edgecolor="white", linewidth=1,
                label="Wrong content (another rollout's file, build or test output)" if y == 0 else None)
        note = f"{r['reused_calls']} reused · {wrong} wrong ({r['wrong_content_%']:.0f}%)"
        ax.annotate(note, (r["reused_calls"], y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(order)), [n for _, n in order])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Reused tool calls")
    ax.set_xlim(0, max(r["reused_calls"] for r in rows.values()) * 1.6)
    ax.set_title("Ignoring history reuses more, but returns wrong content", pad=20)
    ax.text(0, 1.02, label, transform=ax.transAxes, fontsize=9, color=TEXT_2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=1, fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("analysis_json")
    p.add_argument("--out", default="figures")
    p.add_argument("--label", action="append", default=[], help="prefix=Display name")
    p.add_argument("--safety-dataset", help="prefix to use for the safety figure (default: last)")
    a = p.parse_args()
    data = json.loads(Path(a.analysis_json).read_text())[:2]
    labels = {d["dataset"]: d["dataset"] for d in data}
    labels.update(dict(x.split("=", 1) for x in a.label))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_by_turn(data, labels, out / "fig_reuse_by_turn.png")
    fig_vs_k(data, labels, out / "fig_reuse_vs_rollouts.png")
    sd = next((d for d in data if d["dataset"] == a.safety_dataset), data[-1])
    fig_safety(sd, labels[sd["dataset"]], out / "fig_reuse_safety.png")
    print("wrote", *sorted(str(f) for f in out.glob("fig_*.png")))


if __name__ == "__main__":
    main()
