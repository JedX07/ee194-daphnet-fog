"""Generate report Figure 6 from saved cue-analysis results.

Run: python cue_analysis/figures/build_report_figure.py
Outputs: cue_analysis/results/figure_exports/report/
"""
from pathlib import Path
import hashlib
import itertools
import json
import math
import os
import platform
import re

ROOT = Path(__file__).resolve().parent
EXPORTS = ROOT.parent / "results" / "figure_exports"
OUT = EXPORTS / "report"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(EXPORTS / ".matplotlib_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.text import Text
from PIL import Image
from plot_data import load_plot_data

WIDTH_IN, HEIGHT_IN, DPI = 3.15, 3.65, 300
ORIGINAL, TRANSFERRED = "#147D86", "#CC7041"
INK, MUTED, GRID = "#1F2933", "#6A737D", "#DDE2E6"
MIN_FONT_PT = 9.0
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": MIN_FONT_PT,
    "axes.labelsize": MIN_FONT_PT,
    "axes.titlesize": MIN_FONT_PT,
    "xtick.labelsize": MIN_FONT_PT,
    "ytick.labelsize": MIN_FONT_PT,
    "legend.fontsize": MIN_FONT_PT,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


tables = load_plot_data()
summary = tables["summary"].to_dict(orient="index")
duration = {(row["condition"], row["duration_bin"]): row
            for row in tables["duration"].to_dict(orient="records")}
assert set(summary) == set("ABCD")
assert set(duration) == {(c, b) for c in "CD" for b in ("<2 s", ">=2 s")}
for condition, model, rule in [
    ("A", "Handcrafted LR", "Original rule"),
    ("B", "Handcrafted LR", "Transferred rule"),
    ("C", "Hybrid LR", "Original rule"),
    ("D", "Hybrid LR", "Transferred rule"),
]:
    assert summary[condition]["model"] == model
    assert summary[condition]["rule"] == rule
    assert int(summary[condition]["n_subjects"]) == 10
    assert int(summary[condition]["n_event_subjects"]) == 8
    assert int(summary[condition]["n_seeds"]) == 3
for (condition, group), row in duration.items():
    assert int(row["n_participants"]) == (7 if group == "<2 s" else 8)
    assert int(row["events_per_seed"]) == (48 if group == "<2 s" else 189)

fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI, facecolor="white")
# Coordinates are fixed at the intended report insertion size.
fig.text(0.045, 0.980, "(a) Handcrafted (A, B); hybrid (C, D)",
         va="top", fontsize=9, weight="bold")
fig.legend(handles=[
    Patch(facecolor=ORIGINAL, edgecolor="none", label="Original (A, C)"),
    Patch(facecolor=TRANSFERRED, edgecolor="none", label="Transferred (B, D)"),
], loc="upper center", bbox_to_anchor=(0.535, 0.931), ncol=2,
    frameon=False, handlelength=0.7, handletextpad=0.3,
    columnspacing=0.8, borderaxespad=0.0, borderpad=0.0)

ax_a = fig.add_axes([0.225, 0.605, 0.735, 0.267])
ax_a.set(xlim=(0, 6.2), ylim=(63, 81.5),
         xticks=[0, 2, 4, 6], yticks=[65, 70, 75, 80])
ax_a.set_xlabel("Cues outside freezing /\navailable minute", labelpad=3)
ax_a.set_ylabel("Episodes with\n≥1 cue (%)", labelpad=4)
ax_a.tick_params(length=2.5, width=0.65, pad=2.5)
ax_a.grid(color=GRID, linewidth=0.5)
ax_a.set_axisbelow(True)

points = {}
for condition in "ABCD":
    row = summary[condition]
    points[condition] = (
        float(row["false_cues_per_available_minute"]),
        100 * float(row["event_sensitivity"]),
    )
for old, new in [("A", "B"), ("C", "D")]:
    ax_a.annotate("", xy=points[new], xytext=points[old],
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8,
                        shrinkA=4, shrinkB=4, mutation_scale=8), zorder=2)
for condition, (x, y) in points.items():
    color = ORIGINAL if condition in "AC" else TRANSFERRED
    marker = "o" if condition in "AB" else "^"
    ax_a.scatter([x], [y], s=28, color=color, marker=marker,
                 edgecolors="white", linewidths=0.45, zorder=3)
    ax_a.annotate(condition, (x, y), xytext=(4, 4),
                  textcoords="offset points", fontsize=9, weight="bold",
                  ha="left", va="bottom", color=INK, zorder=4)

fig.text(0.045, 0.453, "(b) Hybrid: episode duration", va="top",
         fontsize=9, weight="bold")
ax_b = fig.add_axes([0.225, 0.145, 0.735, 0.259])
ax_b.set(xlim=(-0.58, 1.58), ylim=(0, 103), xticks=[0, 1],
         xticklabels=["<2 s", "≥2 s"], yticks=[0, 50, 100])
ax_b.set_xlabel("Freeze duration", labelpad=3)
ax_b.set_ylabel("Episodes with\n≥1 cue (%)", labelpad=4)
ax_b.tick_params(length=2.5, width=0.65, pad=2.5)
ax_b.grid(axis="y", color=GRID, linewidth=0.5)
ax_b.set_axisbelow(True)

duration_values = {}
for condition, dx, color in [("C", -0.18, ORIGINAL), ("D", 0.18, TRANSFERRED)]:
    ys = [float(duration[(condition, group)]["macro_coverage_percent"])
          for group in ("<2 s", ">=2 s")]
    xs = [dx, 1 + dx]
    ax_b.bar(xs, ys, width=0.31, color=color, edgecolor="white", linewidth=0.5,
             zorder=3)
    for x, y in zip(xs, ys):
        ax_b.annotate(f"{y:.1f}", (x, y), xytext=(0, 3),
                      textcoords="offset points", ha="center", va="bottom",
                      fontsize=9)
    duration_values[condition] = dict(zip(("<2 s", ">=2 s"), ys))

# Check final-size geometry without opening or emitting a raster image.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
canvas = fig.bbox
texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
bounds = [(t, t.get_window_extent(renderer)) for t in texts]
outside, collisions, small_fonts = [], [], []
for text, box in bounds:
    if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > canvas.width + 0.5 or box.y1 > canvas.height + 0.5:
        outside.append(text.get_text())
    if text.get_fontsize() < MIN_FONT_PT - 1e-10:
        small_fonts.append([text.get_text(), text.get_fontsize()])
for (left, a), (right, b) in itertools.combinations(bounds, 2):
    overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0)
    overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
    if overlap_x > 0.5 and overlap_y > 0.5:
        collisions.append([left.get_text(), right.get_text()])

qa = {
    "size_inches": [WIDTH_IN, HEIGHT_IN],
    "size_points": [WIDTH_IN * 72, HEIGHT_IN * 72],
    "png_dpi": DPI,
    "minimum_font_pt": min(text.get_fontsize() for text in texts),
    "resolved_font": font_manager.findfont("DejaVu Sans"),
    "text_outside_canvas": outside,
    "text_box_collisions": collisions,
    "fonts_below_minimum": small_fonts,
    "panel_a_values": {c: {"outside_freeze_cues_per_available_minute": xy[0],
                           "participant_mean_episode_coverage_percent": xy[1]}
                       for c, xy in points.items()},
    "panel_b_values": duration_values,
    "text_boxes_points_from_bottom_left": [
        {"text": text.get_text(), "font_pt": text.get_fontsize(),
         "bounds": [round(value * 72 / DPI, 3)
                    for value in (box.x0, box.y0, box.x1, box.y1)]}
        for text, box in bounds],
    "python": platform.python_version(),
    "matplotlib": matplotlib.__version__,
    "verification_method": "Final-size Agg text geometry, source-data assertions, PNG/PDF metadata; no image viewing.",
}
if outside or collisions or small_fonts:
    (OUT / "figure_checks.json").write_text(json.dumps(qa, indent=2) + "\n")
    raise AssertionError(json.dumps({"outside": outside, "collisions": collisions,
                                    "small_fonts": small_fonts}, indent=2))

stem = OUT / "fig6_cue_rule_comparison"
fig.savefig(stem.with_suffix(".png"), dpi=DPI)
fig.savefig(stem.with_suffix(".pdf"), metadata={
    "Title": "Cue-rule tradeoff and episode duration",
    "Subject": "Participant-mean results from frozen Daphnet cue replay",
    "Creator": "Matplotlib; build_report_figure.py",
})
plt.close(fig)
with Image.open(stem.with_suffix(".png")) as image:
    qa["png_pixels"] = list(image.size)
    qa["png_resolution_metadata"] = list(image.info.get("dpi", []))
    assert image.size == (945, 1095)
pdf = stem.with_suffix(".pdf").read_bytes()
box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
assert box is not None
qa["pdf_mediabox_points"] = [float(box[1]), float(box[2])]
assert math.isclose(float(box[1]), WIDTH_IN * 72, abs_tol=1e-5)
assert math.isclose(float(box[2]), HEIGHT_IN * 72, abs_tol=1e-5)
qa["output_sha256"] = {str(stem.with_suffix(ext).name): hashlib.sha256(stem.with_suffix(ext).read_bytes()).hexdigest()
                       for ext in (".png", ".pdf")}
(OUT / "figure_checks.json").write_text(json.dumps(qa, indent=2) + "\n")
print(json.dumps({"png": str(stem.with_suffix(".png")),
                  "pdf": str(stem.with_suffix(".pdf")),
                  "size_inches": qa["size_inches"],
                  "png_pixels": qa["png_pixels"],
                  "minimum_font_pt": qa["minimum_font_pt"],
                  "collisions": len(collisions), "outside": len(outside)}, indent=2))
