#!/usr/bin/env python3
"""Generate README summary charts under docs/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def plot_parallel_turn_fraction() -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    labels = ["DeepSWE A3\n(27B · Pi)", "TMax T2\n(27B · Pi)"]
    vals = [4.8, 15.0]
    colors = ["#6b7280", "#1e4b7a"]
    bars = ax.bar(labels, vals, width=0.55, color=colors)
    ax.set_ylim(0, 20)
    ax.set_ylabel("Turns with >1 tool call (%)")
    ax.set_title("Natural parallel emission (Exp A)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom")
    fig.savefig(OUT / "fig_parallel_turn_fraction.png")
    plt.close(fig)


def plot_tmax_hit_rates() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    groups = ["No cache", "Sequential\nTVCache", "Parallel\n(Design A)"]
    call_hits = [0.0, 17.5, 13.3]
    turn_hits = [0.0, 15.4, 10.2]
    wait_saved = [0.0, 14.8, 18.8]

    x = np.arange(len(groups))
    w = 0.25
    b1 = ax.bar(x - w, call_hits, width=w, label="Call hit %", color="#1e4b7a")
    b2 = ax.bar(x, turn_hits, width=w, label="Turn hit %", color="#5a8ec0")
    b3 = ax.bar(x + w, wait_saved, width=w, label="Wait saved %", color="#2f9e6f")

    ax.set_xticks(x, groups)
    ax.set_ylim(0, 23)
    ax.set_ylabel("Percent (%)")
    ax.set_title("TMax-8 (Qwen3.8-27B · Harbor + Pi · pass@5 = 8/8)")
    ax.legend(frameon=False, loc="upper left")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            if v > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.4,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                )
    fig.savefig(OUT / "fig_tmax_hit_rates.png")
    plt.close(fig)


def plot_osworld_hit_saved() -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    groups = ["None", "Sequential", "Parallel (Design A)"]
    call_hits = [0.0, 1.2, 14.4]
    wait_saved = [0.0, 1.0, 13.2]

    x = np.arange(len(groups))
    w = 0.34
    b1 = ax.bar(x - w / 2, call_hits, width=w, label="Call hit %", color="#0f6b4e")
    b2 = ax.bar(x + w / 2, wait_saved, width=w, label="Tool-wait saved %", color="#7ec0a4")

    ax.set_xticks(x, groups)
    ax.set_ylim(0, 18)
    ax.set_ylabel("Percent (%)")
    ax.set_title("OSWorld-8 Impress · k=5 · session.step RPC")
    ax.legend(frameon=False, loc="upper left")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
            )
    fig.savefig(OUT / "fig_osworld_hit_saved.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_parallel_turn_fraction()
    plot_tmax_hit_rates()
    plot_osworld_hit_saved()
    print(f"Wrote README figures to {OUT}")


if __name__ == "__main__":
    main()
