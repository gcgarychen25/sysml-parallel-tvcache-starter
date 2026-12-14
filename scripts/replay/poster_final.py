#!/usr/bin/env python3
"""The two poster figures for the simulated replay (WildClawBench), drawn from poster_experiments.py output.

  python scripts/replay/poster_final.py results/replay/poster/data.json --out results/replay/poster

  fig_reuse    (Fig. 4) Share of tool calls, and of whole turns, served from cache: TVCache vs ours, with ours
               split into stored hits and in-flight joins, task-level 95% bootstrap CIs, and a third panel with
               the paired difference (ours - TVCache). Each slice label carries its tasks / runs / calls.
  fig_latency  (Fig. 5) Tool waiting time relative to no cache (x, lower is better), as a ladder that changes
               one thing at a time: TVCache -> no gateway lock -> our keys/storage -> + in-flight joins.
  fig4_fig5_numbers.md  every number on both figures, for the poster text.

No simulation is run; everything comes from data.json. Stored/in-flight split, CIs and the ladder need a
data.json written by the current poster_experiments.py (it saves per-task counts and the variant systems).
With an older data.json the figures fall back to point estimates and say so.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtrans  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
COLOR = {"none": "#9c9c9c", "tvcache_seq": "#f47230", "tvcache_nolock": "#f9a57c",
         "parallel_nocoalesce": "#7fb2ee", "parallel": "#257de0"}
JOIN = "#a9cdf5"  # in-flight joins (lighter blue, hatched)
LABEL = {"none": "No cache", "tvcache_seq": "TVCache", "tvcache_nolock": "TVCache, no gateway lock",
         "parallel_nocoalesce": "Ours, no in-flight joins", "parallel": "Parallel TVCache (ours)"}
SHORT_LABEL = {"tvcache_seq": "TVCache", "tvcache_nolock": "TVCache (no lock)"}
LADDER = [  # Fig. 5 order: each step changes one thing
    ("none", "No\ncache"),
    ("tvcache_seq", "TVCache\n(gateway lock)"),
    ("tvcache_nolock", "TVCache\nno lock"),
    ("parallel_nocoalesce", "Ours\nno joins"),
    ("parallel", "Ours"),
]
ALL = "All WildClaw"
# rows: (slice label or ALL or None for a group header, text)
ROWS = [
    (ALL, "All 8 slices (pooled)"),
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
# per-task row written by poster_experiments.py (PER_TASK_FIELDS)
CALLS, STORED, INFL, TURNS, FULL, FULL_STORED, WAIT, WAIT_NONE = range(8)


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11,
        "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "hatch.linewidth": 0.6,
    })


def R(d, ds, kind, p):
    return ((d["results"].get(ds, {}).get(kind, {}).get(p, {})) or {}).get("1.0") or {}


def has(d, p) -> bool:
    return p in d.get("systems", []) and bool(R(d, ALL, "main", p))


def save(fig, out: Path, name: str, fmts) -> None:
    for f in fmts:
        fig.savefig(out / f"{name}.{f}")
    plt.close(fig)
    print(f"  {out / name}.{{{','.join(fmts)}}}")


# ------------------------------------------------------------------ statistics
class Stats:
    """Point estimates and paired task-level bootstrap CIs for one row (slice)."""

    METRICS = {
        "call": lambda s: (s[:, STORED] + s[:, INFL]) / s[:, CALLS],
        "call_stored": lambda s: s[:, STORED] / s[:, CALLS],
        "call_infl": lambda s: s[:, INFL] / s[:, CALLS],
        "turn": lambda s: s[:, FULL] / s[:, TURNS],
        "turn_stored": lambda s: s[:, FULL_STORED] / s[:, TURNS],
        "wait": lambda s: s[:, WAIT] / s[:, WAIT_NONE],
    }
    FALLBACK = {"call": "per_call_hit_rate", "call_stored": "stored_hit_rate", "call_infl": "inflight_hit_rate",
                "turn": "per_turn_full_hit_rate"}

    def __init__(self, d, ds, systems, n_boot: int, seed: int):
        self.d, self.ds = d, ds
        pts = {p: R(d, ds, "main", p).get("per_task") for p in systems}
        self.has_per_task = all(pts.values())
        self.point, self.samples = {}, {}
        tasks = sorted(set.intersection(*(set(v) for v in pts.values()))) if self.has_per_task else []
        self.boot = bool(tasks) and n_boot > 0
        if not tasks:
            return
        idx = np.random.default_rng(seed).integers(0, len(tasks), size=(n_boot, len(tasks))) if self.boot else None
        with np.errstate(invalid="ignore", divide="ignore"):
            for p, pt in pts.items():
                a = np.array([pt[t] for t in tasks], dtype=float)
                tot = a.sum(axis=0, keepdims=True)
                bs = a[idx].sum(axis=1) if idx is not None else None
                for m, f in self.METRICS.items():
                    val = float(f(tot)[0])
                    if np.isfinite(val):
                        self.point[(p, m)] = val
                    if bs is not None:
                        self.samples[(p, m)] = f(bs)

    def value(self, p, m):
        if (p, m) in self.point:
            return self.point[(p, m)]
        r = R(self.d, self.ds, "main", p)
        if m == "wait":
            return r["tool_wait_s"] / r["tool_wait_none_s"] if r.get("tool_wait_none_s") else None
        return r.get(self.FALLBACK.get(m, ""))

    def ci(self, p, m):
        s = self.samples.get((p, m))
        if s is None:
            return None
        s = s[np.isfinite(s)]
        return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else None

    def diff(self, a, b, m):
        """(a - b) point and 95% CI, paired over the same task resamples."""
        va, vb = self.value(a, m), self.value(b, m)
        if va is None or vb is None:
            return None, None
        if (a, m) not in self.samples:
            return va - vb, None
        s = self.samples[(a, m)] - self.samples[(b, m)]
        s = s[np.isfinite(s)]
        return va - vb, (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else None


# ------------------------------------------------------------------ rows and labels
def rows_for(d):
    present = set(d["results"])
    n_slices = len(d.get("slices") or [])
    out, pending = [], None
    for k, t in ROWS:
        if k is None:
            pending = (k, t)
        elif k in present:
            if pending:
                out.append(pending)
                pending = None
            if k == ALL and n_slices and n_slices != 8:
                t = f"All {n_slices} slices (pooled)" if n_slices > 1 else "All (pooled)"
            out.append((k, t))
    known = {k for k, _ in ROWS}
    extra = [s for s in d.get("slices", []) if s not in known and s in present]
    if extra:
        out += [(None, "Other slices")] + [(s, s) for s in extra]
    return out


def meta_text(d, k) -> str:
    m = d.get("meta", {}).get(k) or {}
    if not m:
        return ""
    return f"{m.get('tasks', 0)} tasks · {m.get('trials', 0)} runs · {m.get('calls', 0):,} calls"


def draw_row_labels(ax, rows, y, d):
    ax.set_yticks(y, [""] * len(y))
    tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
    for yi, (k, t) in zip(y, rows):
        if k is None:
            ax.text(-0.03, yi, t, transform=tr, ha="right", va="center", fontsize=10, color=INK2, style="italic")
            continue
        ax.text(-0.03, yi + 0.14, t, transform=tr, ha="right", va="center", fontsize=10.5, color=INK,
                fontweight="bold" if k == ALL else "normal")
        mt = meta_text(d, k)
        if mt:
            ax.text(-0.03, yi - 0.24, mt, transform=tr, ha="right", va="center", fontsize=8, color=INK2)


def pct(v, digits=1):
    return "—" if v is None else f"{100 * v:.{digits}f}%"


def _err(val: float, ci: tuple[float, float]) -> list[list[float]]:
    return [[max(0.0, val - ci[0])], [max(0.0, ci[1] - val)]]


# ------------------------------------------------------------------ Fig. 4: reuse
def fig_reuse(d, out, fmts, base, ours, n_boot, seed):
    rows = rows_for(d)
    stats = {k: Stats(d, k, [base, ours], n_boot, seed) for k, _ in rows if k is not None}
    booted = all(s.boot for s in stats.values())
    n = len(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 0.5 * n + 2.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1, 0.85], "wspace": 0.12})
    y = list(range(n))[::-1]
    h = 0.34
    panels = (("call", "call_stored", "call_infl", "(a) Tool calls served from cache"),
              ("turn", "turn_stored", None, "(b) Turns served entirely from cache"))
    for ax, (m, m_st, m_in, title) in zip(axes[:2], panels):
        top = 0.0
        for yi, (k, _) in zip(y, rows):
            if k is None:
                continue
            st = stats[k]
            yb, yo = yi + h / 2, yi - h / 2
            bold = "bold" if k == ALL else "normal"
            # baseline
            vb = st.value(base, m) or 0.0
            ax.barh(yb, vb, h * 0.92, color=COLOR[base], linewidth=0)
            cb = st.ci(base, m)
            if cb:
                ax.errorbar(vb, yb, xerr=_err(vb, cb), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
            ax.text(max(vb, cb[1] if cb else 0), yb, f" {pct(vb)}", va="center", fontsize=8.5, color=INK,
                    fontweight=bold)
            # ours: stored hits + in-flight joins
            vo = st.value(ours, m) or 0.0
            vs = st.value(ours, m_st)
            if vs is None:
                ax.barh(yo, vo, h * 0.92, color=COLOR[ours], linewidth=0)
            else:
                vs = min(vs, vo)
                ax.barh(yo, vs, h * 0.92, color=COLOR[ours], linewidth=0)
                ax.barh(yo, vo - vs, h * 0.92, left=vs, color=JOIN, edgecolor=COLOR[ours], hatch="////",
                        linewidth=0)
            co = st.ci(ours, m)
            if co:
                ax.errorbar(vo, yo, xerr=_err(vo, co), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
            ax.text(max(vo, co[1] if co else 0), yo, f" {pct(vo)}", va="center", fontsize=8.5, color=INK,
                    fontweight=bold)
            top = max(top, vb, vo, cb[1] if cb else 0, co[1] if co else 0)
        top = top or 0.01
        ax.set_xlim(0, top * 1.28)
        step = 0.005 if top < 0.03 else (0.01 if top < 0.06 else (0.02 if top < 0.14 else 0.05))
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
        ax.set_title(title, pad=18)
        ax.text(0, 1.012, f"x-axis 0–{100 * top * 1.28:.0f}%", transform=ax.transAxes, fontsize=9, color=INK2,
                va="bottom")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    # (c) paired difference
    ax = axes[2]
    lo = hi = 0.0
    for yi, (k, _) in zip(y, rows):
        if k is None:
            continue
        for m, off, mk, col in (("call", 0.13, "o", COLOR[ours]), ("turn", -0.13, "s", INK2)):
            v, ci = stats[k].diff(ours, base, m)
            if v is None:
                continue
            if ci:
                ax.plot([ci[0], ci[1]], [yi + off] * 2, color=col, linewidth=1.4, solid_capstyle="butt")
                lo, hi = min(lo, ci[0]), max(hi, ci[1])
            ax.plot([v], [yi + off], marker=mk, color=col, markersize=5.5 if k == ALL else 4.5,
                    markeredgecolor="white", markeredgewidth=0.6, linestyle="none")
            lo, hi = min(lo, v), max(hi, v)
    ax.axvline(0, color=INK2, linewidth=1)
    span = (hi - lo) or 0.01
    ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:+.1f}" if abs(v) > 1e-12 else "0"))
    ax.set_title(f"(c) Ours − {SHORT_LABEL.get(base, LABEL[base])}", pad=18)
    if booted:
        sub_c = "percentage points, 95% CI"
    elif n_boot <= 0:
        sub_c = "percentage points (no CIs: --boot 0)"
    else:
        sub_c = "percentage points (no CIs: old data.json)"
    ax.text(0, 1.012, sub_c, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    # shared row decoration
    for a in axes:
        a.axhspan(y[0] - 0.5, y[0] + 0.5, color=BAND, zorder=0, linewidth=0)
        for yi, (k, _) in zip(y, rows):
            if k is None:
                a.axhline(yi + 0.5, color=AXIS, linewidth=0.8)
        a.set_ylim(y[-1] - 0.6, y[0] + 0.6)
    draw_row_labels(axes[0], rows, y, d)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[base]),
               plt.Rectangle((0, 0), 1, 1, color=COLOR[ours]),
               plt.Rectangle((0, 0), 1, 1, facecolor=JOIN, edgecolor=COLOR[ours], hatch="////", linewidth=0),
               plt.Line2D([], [], marker="o", color=COLOR[ours], linestyle="none"),
               plt.Line2D([], [], marker="s", color=INK2, linestyle="none")]
    labels = [LABEL[base], "Ours: stored hits", "Ours: in-flight joins", "(c) calls", "(c) full turns"]
    if all(s.value(ours, "call_stored") is None for s in stats.values()):  # old data.json: no split to show
        handles, labels = [handles[0], handles[1]] + handles[3:], [LABEL[base], LABEL[ours]] + labels[3:]
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.55, 1.0))
    note = ("Same public WildClawBench trajectories replayed through both caches; each task's runs start together. "
            "Pooled row weighs slices by calls.")
    if booted:
        note += f" Bars: 95% CI over {n_boot:,} task resamples; (c) is paired."
    fig.text(0.55, -0.005, note, ha="center", va="top", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.2, right=0.98, top=1 - 1.05 / (0.5 * n + 2.2), bottom=0.6 / (0.5 * n + 2.2))
    save(fig, out, "fig_reuse", fmts)
    return stats


# ------------------------------------------------------------------ Fig. 5: latency ladder
def fig_latency(d, out, fmts, n_boot, seed):
    systems = [(p, lab) for p, lab in LADDER if p == "none" or has(d, p)]
    cache_sys = [p for p, _ in systems if p != "none"]
    st = Stats(d, ALL, cache_sys, n_boot, seed)
    vals = {p: (1.0 if p == "none" else st.value(p, "wait")) for p, _ in systems}
    fig, ax = plt.subplots(figsize=(1.15 * len(systems) + 1.2, 3.9))
    xs = list(range(len(systems)))
    top = 1.0
    for x, (p, _) in zip(xs, systems):
        v = vals[p]
        if v is None:
            continue
        ax.bar(x, v, 0.62, color=COLOR[p], linewidth=0)
        ci = st.ci(p, "wait") if p != "none" else None
        if ci:
            ax.errorbar(x, v, yerr=_err(v, ci), fmt="none", ecolor=INK, elinewidth=0.9, capsize=3)
        hi = max(v, ci[1] if ci else 0)
        ax.annotate(f"{v:.1f}×", (x, hi), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11.5, fontweight="bold", color=INK)
        top = max(top, hi)
    ax.axhline(1.0, color=INK2, linewidth=0.9, linestyle="--", zorder=0)
    ax.set_ylim(0, top * 1.22)
    ax.set_xticks(xs, [lab for _, lab in systems])
    ax.tick_params(axis="x", length=0, labelsize=9.5, colors=INK)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_ylabel("Tool waiting time\n(× no cache, lower is better)")
    ax.set_title("Tool waiting time vs. no cache (simulated)")
    lines = []
    if all((vals[p] or 0) > 1.0 for p in cache_sys):
        lines.append("Every cache setting waits longer than no cache: per-call overhead and snapshots cost more "
                     "than reuse saves at these tool latencies.")
    if all(vals.get(k) is not None for k in ("tvcache_nolock", "tvcache_seq", "parallel")):
        lines.append(f"Removing the gateway lock: {vals['tvcache_seq']:.1f}× to {vals['tvcache_nolock']:.1f}×. "
                     f"Our keys + in-flight joins on top: {vals['tvcache_nolock']:.1f}× to {vals['parallel']:.1f}×.")
    if lines:
        fig.text(0.02, -0.01, "\n".join(lines), ha="left", va="top", fontsize=8.5, color=INK2, wrap=True)
    fig.tight_layout()
    save(fig, out, "fig_latency", fmts)
    return st, vals


# ------------------------------------------------------------------ numbers for the poster text
def numbers(d, out, base, ours, stats, lat_stats, lat_vals):
    def ci_txt(ci, pp=False):
        if not ci:
            return ""
        f = (lambda v: f"{100 * v:+.1f}") if pp else (lambda v: f"{100 * v:.1f}%")
        return f" [{f(ci[0])}, {f(ci[1])}]"

    b_hdr = SHORT_LABEL.get(base, LABEL[base])
    L = ["# Fig. 4 / Fig. 5 numbers (simulated replay, WildClawBench)", "",
         f"Baseline: {LABEL[base]} · ours: {LABEL[ours]} · brackets: 95% task-bootstrap CI "
         "(difference columns are paired).", "",
         f"| Slice | Tasks · runs · calls | {b_hdr} call hit | Ours call hit | ours: stored | ours: in-flight | "
         f"Δ call hit (pp) | {b_hdr} full-turn | Ours full-turn | Δ full-turn (pp) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, t in rows_for(d):
        if k is None:
            continue
        s = stats[k]
        dc, dcci = s.diff(ours, base, "call")
        dt, dtci = s.diff(ours, base, "turn")
        L.append(
            f"| {t} | {meta_text(d, k)} | {pct(s.value(base, 'call'))}{ci_txt(s.ci(base, 'call'))} | "
            f"{pct(s.value(ours, 'call'))}{ci_txt(s.ci(ours, 'call'))} | {pct(s.value(ours, 'call_stored'))} | "
            f"{pct(s.value(ours, 'call_infl'))} | {'—' if dc is None else f'{100 * dc:+.1f}'}{ci_txt(dcci, True)} | "
            f"{pct(s.value(base, 'turn'))}{ci_txt(s.ci(base, 'turn'))} | "
            f"{pct(s.value(ours, 'turn'))}{ci_txt(s.ci(ours, 'turn'))} | "
            f"{'—' if dt is None else f'{100 * dt:+.1f}'}{ci_txt(dtci, True)} |")
    if all(s.boot for s in stats.values()):
        sig, tie, lower = [], [], []
        for k, t in rows_for(d):
            if not k:
                continue
            _, cci = stats[k].diff(ours, base, "call")
            if cci and cci[0] > 0:
                sig.append(t)
            _, tci = stats[k].diff(ours, base, "turn")
            if tci and tci[0] <= 0 <= tci[1]:
                tie.append(t)
            elif tci and tci[1] < 0:
                lower.append(t)
        L += ["", f"Call hit, ours higher with the 95% CI above 0: {', '.join(sig) or 'none'}.",
              f"Full-turn hit, CI includes 0 (no clear difference): {', '.join(tie) or 'none'}."]
        if lower:
            L.append(f"Full-turn hit, {b_hdr} higher with the 95% CI below 0: {', '.join(lower)}.")
    elif not any(s.has_per_task for s in stats.values()):
        L += ["", "No CIs: this data.json has no per-task counts. Re-run poster_experiments.py to get them."]
    else:
        L += ["", "No CIs: bootstrap disabled (--boot 0)."]
    L += ["", "## Fig. 5 ladder (All slices pooled)", "", "| System | Tool wait vs no cache | 95% CI |", "|---|---:|---:|"]
    for p, _ in LADDER:
        if p in lat_vals and lat_vals[p] is not None:
            ci = lat_stats.ci(p, "wait") if p != "none" else None
            L.append(f"| {LABEL[p]} | {lat_vals[p]:.2f}× | {'' if not ci else f'{ci[0]:.2f}–{ci[1]:.2f}×'} |")
    (out / "fig4_fig5_numbers.md").write_text("\n".join(L) + "\n")
    print(f"  {out / 'fig4_fig5_numbers.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, nargs="?", default=Path("results/replay/poster/data.json"))
    ap.add_argument("--out", type=Path, default=None, help="default: the data.json folder")
    ap.add_argument("--formats", default="pdf,png")
    ap.add_argument("--baseline", default="tvcache_seq", choices=["tvcache_seq", "tvcache_nolock"],
                    help="system ours is compared with in Fig. 4 (default: TVCache as deployed)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples over tasks (0 = no CIs)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = json.loads(a.data.read_text())
    out = a.out or a.data.parent
    out.mkdir(parents=True, exist_ok=True)
    if not has(d, a.baseline):
        raise SystemExit(f"{a.baseline} is not in {a.data}; re-run poster_experiments.py (without --no-fair)")
    style()
    fmts = [f for f in a.formats.split(",") if f]
    stats = fig_reuse(d, out, fmts, a.baseline, "parallel", a.boot, a.seed)
    lat_stats, lat_vals = fig_latency(d, out, fmts, a.boot, a.seed)
    numbers(d, out, a.baseline, "parallel", stats, lat_stats, lat_vals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
