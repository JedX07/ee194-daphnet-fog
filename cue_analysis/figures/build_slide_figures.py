"""Generate the six presentation plots from saved cue-analysis results.

Run: python cue_analysis/figures/build_slide_figures.py
Outputs: cue_analysis/results/figure_exports/slides/
"""
from pathlib import Path
import hashlib
import itertools
import json
import re
import os
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
EXPORTS = ROOT.parent / "results" / "figure_exports"
EXPORTS.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(EXPORTS / ".matplotlib_cache"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from PIL import Image

from plot_data import load_plot_data

OUT = EXPORTS / "slides"
OUT.mkdir(exist_ok=True)
SIZE = (6.25, 3.40)
DPI = 240
INK, MUTED, GRID = "#22333B", "#5E6F78", "#DCE3E7"
ORIGINAL, TRANSFERRED, FREEZE = "#147D86", "#CC7041", "#EBE5F6"
font_path = font_manager.findfont(font_manager.FontProperties(family=["Arial", "DejaVu Sans"]))
font_name = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRID, "axes.linewidth": .7,
    "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
})

tables = load_plot_data()
summary = tables["summary"]
participants = tables["participants"].sort_values("subject")
duration = tables["duration"]
duration_people = tables["duration_people"]
overlap = tables["overlap"]
replay = tables["replay"]
evidence = tables["evidence"]
checks, values = [], {}


def close(actual, expected, tolerance=1e-8):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def new_figure():
    return plt.figure(figsize=SIZE, facecolor="white", dpi=100)


def rule_legend(fig, y=.985):
    return fig.legend(handles=[
        Line2D([], [], color=ORIGINAL, marker="o", ls="", markersize=5.8, label="Original"),
        Line2D([], [], color=TRANSFERRED, marker="D", ls="", markersize=5.3, label="Transferred"),
    ], loc="upper center", bbox_to_anchor=(.55, y), ncol=2,
        frameon=False, fontsize=11, handletextpad=.35, columnspacing=1.5,
        borderaxespad=0, borderpad=.1)


def readable_text(fig):
    return [t for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip()]


def check_and_save(fig, stem, plotted, containment=None):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    texts = readable_text(fig)
    extents = [(t, t.get_window_extent(renderer)) for t in texts]
    out_of_bounds = []
    for text, box in extents:
        if (box.x0 < -.5 or box.y0 < -.5 or box.x1 > canvas.width + .5
                or box.y1 > canvas.height + .5):
            out_of_bounds.append(text.get_text())
    collisions = []
    for (ta, a), (tb, b) in itertools.combinations(extents, 2):
        width = min(a.x1, b.x1) - max(a.x0, b.x0)
        height = min(a.y1, b.y1) - max(a.y0, b.y0)
        # Half-pixel tolerance avoids incidental boundary contact.
        if width > .5 and height > .5:
            collisions.append([ta.get_text(), tb.get_text()])
    containment_failures = []
    for text, patch in containment or []:
        t, p = text.get_window_extent(renderer), patch.get_window_extent(renderer)
        if t.x0 < p.x0 or t.x1 > p.x1 or t.y0 < p.y0 or t.y1 > p.y1:
            containment_failures.append(text.get_text())
    record = {
        "figure": stem, "size_inches": list(SIZE), "size_points": [450, 244.8],
        "png_pixels": [1500, 816], "resolved_font": font_name,
        "text_count": len(texts), "text_outside_canvas": out_of_bounds,
        "text_collisions": collisions, "label_containment_failures": containment_failures,
        "plotted_values": plotted,
    }
    checks.append(record)
    if out_of_bounds or collisions or containment_failures:
        raise AssertionError(json.dumps(record, indent=2))
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=DPI)
    with Image.open(OUT / f"{stem}.png") as image:
        assert image.size == (1500, 816)
    svg = ET.parse(OUT / f"{stem}.svg").getroot()
    assert svg.attrib["width"] == "450pt" and svg.attrib["height"] == "244.8pt"
    pdf = (OUT / f"{stem}.pdf").read_bytes()
    assert re.search(rb"/MediaBox\s*\[\s*0\s+0\s+450\s+244\.8\s*\]", pdf)
    plt.close(fig)


# Reconcile participant means and the duration summary before plotting.
assert participants.subject.tolist() == [f"S{i:02d}" for i in range(1, 11)]
for condition, prefix in [("C", "original"), ("D", "transferred")]:
    close(participants[f"{prefix}_false_cues_per_available_minute"].mean(),
          summary.loc[condition, "false_cues_per_available_minute"])
    close(participants[f"{prefix}_episode_coverage_percent"].mean(),
          100 * summary.loc[condition, "event_sensitivity"])
for row in duration.itertuples():
    d = duration_people[(duration_people.condition == row.condition)
                        & (duration_people.duration_bin == row.duration_bin)]
    assert d.subject.nunique() == row.n_participants
    close(d.coverage_percent.mean(), row.macro_coverage_percent)


# 1: Only the two-by-two experiment matrix.
fig = new_figure()
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
ax.text(.495, .86, "Original", ha="center", va="center", fontsize=12, color=ORIGINAL)
ax.text(.805, .86, "Transferred", ha="center", va="center", fontsize=12, color=TRANSFERRED)
for y, label in [(.61, "Handcrafted LR"), (.285, "Hybrid LR")]:
    ax.text(.172, y, label, ha="center", va="center", fontsize=11.5)
contained = []
for letter, x, y, color in [("A", .35, .475, ORIGINAL), ("B", .66, .475, TRANSFERRED),
                             ("C", .35, .15, ORIGINAL), ("D", .66, .15, TRANSFERRED)]:
    rect = Rectangle((x, y), .29, .27, facecolor=color + "16", edgecolor=color, lw=1)
    ax.add_patch(rect)
    text = ax.text(x + .145, y + .135, letter, ha="center", va="center",
                   fontsize=20, weight="bold", color=color)
    contained.append((text, rect))
check_and_save(fig, "01_detector_and_cue_rules", {
    "A": ["Handcrafted LR", "Original"], "B": ["Handcrafted LR", "Transferred"],
    "C": ["Hybrid LR", "Original"], "D": ["Hybrid LR", "Transferred"],
}, contained)


# 2: Saved real S06 segment, using already-replayed full-block cue flags.
assert len(replay) == evidence["verification"]["decision_rows"] == 80
close(replay.threshold, evidence["detector_threshold"])
assert np.array_equal(replay.positive_decision.astype(bool),
                      replay.hybrid_lr_score >= replay.threshold)
fig = new_figure()
axes = [fig.add_axes([.17, .46, .80, .39]),
        fig.add_axes([.17, .30, .80, .105]),
        fig.add_axes([.17, .14, .80, .105])]
for ax in axes:
    ax.set_xlim(0, evidence["display_duration_s"])
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.grid(axis="x", color=GRID, lw=.5, alpha=.8)
    for event in evidence["events"]:
        ax.axvspan(event["onset_relative_s"], event["offset_relative_s"], color=FREEZE, zorder=0)
axes[0].step(replay.time_relative_s, replay.hybrid_lr_score, where="post", color=INK, lw=1.25)
axes[0].axhline(evidence["detector_threshold"], color=MUTED, ls="--", lw=.85)
axes[0].set(ylim=(0, 1.02), yticks=[0, .5, 1])
axes[0].set_ylabel("LR score", labelpad=6)
axes[0].tick_params(axis="x", labelbottom=False)
cue_times = {}
for ax, condition, label, field, color in zip(axes[1:], ["C", "D"], ["Original", "Transferred"],
        ["original_cue", "transferred_cue"], [ORIGINAL, TRANSFERRED]):
    times = replay.loc[replay[field].astype(bool), "time_relative_s"].to_numpy()
    expected = [c["time_relative_s"] for c in evidence["cues"] if c["condition"] == condition]
    close(times, expected)
    cue_times[condition] = times.tolist()
    ax.set(ylim=(-.6, .6), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.axhline(0, color=GRID, lw=.7)
    ax.scatter(times, np.zeros(len(times)), marker="|", s=145, color=color, linewidths=1.8, zorder=3)
    ax.text(-.025, .5, label, transform=ax.transAxes, ha="right", va="center",
            fontsize=10.5, color=color)
axes[1].tick_params(axis="x", labelbottom=False)
axes[2].set_xlabel("Time in segment (s)", labelpad=4)
fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=FREEZE, label="Annotated freeze"),
                    Line2D([], [], color=MUTED, ls="--", lw=.85, label="Cutoff 0.65")],
           loc="upper center", bbox_to_anchor=(.57, .985), ncol=2,
           fontsize=10.5, frameon=False, handlelength=1.4, columnspacing=1.1,
           handletextpad=.45, borderaxespad=0)
check_and_save(fig, "02_real_replay_timeline", {
    "subject": "S06", "seed": 2026, "absolute_interval_s": [792, 832],
    "threshold": .65, "decision_rows": 80, "cue_times_relative_s": cue_times,
    "freeze_intervals_relative_s": [[e["onset_relative_s"], e["offset_relative_s"]]
                                    for e in evidence["events"]],
})


# 3: Four-condition tradeoff, with only A-D labels and within-detector arrows.
fig = new_figure()
ax = fig.add_axes([.135, .19, .83, .66])
ax.set(xlim=(0, 6.2), ylim=(62, 81), xticks=[0, 1, 2, 3, 4, 5, 6], yticks=[65, 70, 75, 80])
ax.set_xlabel("False cues / available minute", labelpad=5)
ax.set_ylabel("Episodes cued (%)", labelpad=7)
ax.grid(color=GRID, lw=.55)
ax.set_axisbelow(True)
plotted = {}
for old, new in [("A", "B"), ("C", "D")]:
    xy = [(float(summary.loc[k, "false_cues_per_available_minute"]),
           float(100 * summary.loc[k, "event_sensitivity"])) for k in (old, new)]
    ax.annotate("", xy=xy[1], xytext=xy[0], arrowprops={
        "arrowstyle": "-|>", "color": MUTED, "lw": 1.15,
        "shrinkA": 6, "shrinkB": 6, "mutation_scale": 10})
for condition in "ABCD":
    x = float(summary.loc[condition, "false_cues_per_available_minute"])
    y = float(100 * summary.loc[condition, "event_sensitivity"])
    plotted[condition] = {"false_cues_per_available_minute": x, "coverage_percent": y}
    color, marker = (ORIGINAL, "o") if condition in "AC" else (TRANSFERRED, "D")
    ax.scatter(x, y, color=color, marker=marker, s=47, edgecolor="white", lw=.7, zorder=3)
    ax.annotate(condition, (x, y), xytext=(7, 4), textcoords="offset points",
                color=color, fontsize=12, weight="bold")
rule_legend(fig)
check_and_save(fig, "03_four_condition_tradeoff", plotted)


# 4: Two Hybrid-only participant panels; every participant retains one row.
fig = new_figure()
axes = [fig.add_axes([.10, .19, .35, .67]), fig.add_axes([.60, .19, .37, .67])]
plotted = []
for ax in axes:
    ax.set_ylim(9.65, -.65)
    ax.set_yticks(range(10), participants.subject)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.set_axisbelow(True)
for ax, metric, limits, ticks, label in [
    (axes[0], "false_cues_per_available_minute", (0, 14), [0, 5, 10], "False cues / available min"),
    (axes[1], "episode_coverage_percent", (0, 103), [0, 50, 100], "Episodes cued (%)"),
]:
    for i, row in enumerate(participants.itertuples(index=False)):
        old, new = getattr(row, "original_" + metric), getattr(row, "transferred_" + metric)
        if pd.isna(old):
            assert row.subject in ("S04", "S10") and pd.isna(new)
            ax.text(4, i, "n/a", fontsize=10.5, va="center", color=MUTED)
        else:
            ax.plot([old, new], [i, i], color="#9DAAB0", lw=1.15, zorder=1)
            ax.scatter(old, i, color=ORIGINAL, marker="o", s=27, zorder=3)
            ax.scatter(new, i, color=TRANSFERRED, marker="D", s=23, zorder=4)
        plotted.append({"subject": row.subject, "metric": metric,
                        "original": None if pd.isna(old) else old,
                        "transferred": None if pd.isna(new) else new})
    ax.set(xlim=limits, xticks=ticks)
    ax.set_xlabel(label, fontsize=10.5, labelpad=5)
rule_legend(fig)
check_and_save(fig, "04_participant_tradeoffs", plotted)


# 5: Group means only; four value labels and no individual trajectories.
fig = new_figure()
ax = fig.add_axes([.135, .18, .83, .67])
plotted, contained = [], []
for i, (condition, color, offset) in enumerate([("C", ORIGINAL, -.19), ("D", TRANSFERRED, .19)]):
    rows = duration[duration.condition == condition].set_index("duration_bin")
    heights = rows.loc[["<2 s", ">=2 s"], "macro_coverage_percent"].to_numpy()
    bars = ax.bar(np.array([0, 1]) + offset, heights, width=.31, color=color, zorder=3)
    for category, bar, height in zip(["<2 s", ">=2 s"], bars, heights):
        ax.annotate(f"{height:.1f}%", (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    color=color, fontsize=11.5)
        plotted.append({"condition": condition, "duration_bin": category,
                        "macro_coverage_percent": float(height)})
ax.set(xlim=(-.6, 1.6), ylim=(0, 105), xticks=[0, 1],
       xticklabels=["Under 2 s", "≥2 s"], yticks=[0, 25, 50, 75, 100])
ax.set_ylabel("Episodes cued (%)", labelpad=7)
ax.grid(axis="y", color=GRID, lw=.55)
ax.set_axisbelow(True)
rule_legend(fig)
check_and_save(fig, "05_short_and_long_freezes", plotted)


# 6: Integer episode overlap for each seed; four categories, no pooled mean.
fig = new_figure()
ax = fig.add_axes([.17, .19, .80, .57])
categories = ["Both rules", "Original only", "Transferred only", "Neither rule"]
colors = ["#526F7F", ORIGINAL, TRANSFERRED, "#D7DFE3"]
plotted, contained = [], []
for y, seed in enumerate([2026, 2027, 2028]):
    rows = overlap[overlap.seed == seed].set_index("transition")
    left = 0
    counts = []
    for category, color in zip(categories, colors):
        count = int(rows.loc[category, "events"])
        bar = ax.barh(y, count, left=left, height=.58, color=color, edgecolor="white", lw=.65)[0]
        text = ax.text(left + count / 2, y, str(count), ha="center", va="center",
                       color=INK if category in ("Transferred only", "Neither rule") else "white",
                       fontsize=11)
        contained.append((text, bar))
        counts.append(count)
        left += count
    assert left == 237
    plotted.append({"seed": seed, **dict(zip(categories, counts))})
ax.set(xlim=(0, 237), ylim=(2.6, -.6), yticks=[0, 1, 2],
       yticklabels=["2026", "2027", "2028"], xticks=[0, 50, 100, 150, 200, 237])
ax.set_xlabel("Freezing episodes", labelpad=5)
ax.set_ylabel("Seed", labelpad=9)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=color, label=category)
                    for category, color in zip(categories, colors)],
           loc="upper center", bbox_to_anchor=(.56, .99), ncol=2, frameon=False,
           fontsize=10.5, handlelength=1.05, handletextpad=.4, columnspacing=1.3,
           labelspacing=.4, borderaxespad=0)
check_and_save(fig, "06_same_episode_overlap", plotted, contained)


manifest = {"source_directory": "cue_analysis", "font": font_name,
            "source_files": [{"file": str(p.relative_to(ROOT.parent)),
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in tables["source_files"]],
            "figures": checks,
            "qa_scope": "CSV/JSON source reconciliation; text bounds and pairwise collisions; "
                        "matrix/stack-label containment; PNG/SVG/PDF dimensions. No images viewed or emitted."}
(OUT / "figure_checks.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
print(json.dumps({"figures": len(checks), "formats": ["png", "svg", "pdf"],
                  "png_pixels": [1500, 816], "points": [450, 244.8],
                  "font": font_name, "qa": "passed", "output_directory": str(OUT)}, indent=2))
