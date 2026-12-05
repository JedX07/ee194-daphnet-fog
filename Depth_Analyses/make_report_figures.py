"""Builds the figures used in the final report from the saved result tables.
Run from the repository root:  python Depth_Analyses/make_report_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Depth_Analyses" / "report_figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
GRAY, TEAL, ORANGE, SLATE = "#9aa7b1", "#13808a", "#c96a3b", "#5b7186"

# ---------- Figure 1: system pipeline ----------
fig, ax = plt.subplots(figsize=(7.1, 1.25), dpi=300); ax.axis("off"); ax.set_xlim(0, 7.1); ax.set_ylim(0, 1.25)
boxes = [("Sensor", "3 tri-axial\naccelerometers\nankle, thigh, trunk\n64 Hz"),
         ("Processing", "quality gate\ncausal 20 Hz\nlow-pass filter\n4 s window / 0.5 s"),
         ("Features", "time (RMS, var.)\nfrequency bands\n0.5-3, 3-8 Hz\nor CNN-learned"),
         ("Decoder", "LDA, LR\n(CNN, MLP, hybrid)\nnested leave-one-\nperson-out"),
         ("Actuator", "simulated cue\n2 positives\nin a row\n2 s cooldown"),
         ("Feedback", "auditory cue\nto resume\nwalking\n(not delivered)")]
w, gap = 1.05, 0.16
for i, (t, d) in enumerate(boxes):
    x = 0.05 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.05), w, 1.1, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="#e6f2f2" if i not in (4, 5) else "#fbeee6", ec=TEAL if i not in (4, 5) else ORANGE, lw=1))
    ax.text(x + w / 2, 0.93, t, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#17303d")
    ax.text(x + w / 2, 0.42, d, ha="center", va="center", fontsize=6.2, color="#1f2d36", linespacing=1.25)
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x + w + gap - 0.01, 0.6), xytext=(x + w + 0.01, 0.6),
                    arrowprops=dict(arrowstyle="-|>", color="#4a5a66", lw=0.9))
fig.savefig(OUT / "fig1_pipeline.png", bbox_inches="tight"); plt.close(fig)

# ---------- Figure 4: sensor remounting (rotation) ----------
rot = ROOT / "Rotation_Robustness_Analysis"
s = pd.read_csv(rot / "rotation_summary.csv"); p = pd.read_csv(rot / "rotation_each_participant_LR.csv")
LAB = {"Per-axis": ("Per-axis (current)", SLATE), "Orientation-free": ("Magnitude", ORANGE),
       "Per-axis + rotation-augmented training": ("Rotation-augmented", TEAL)}
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})
for f, (lab, c) in LAB.items():
    d = s[(s.decoder == "LR") & (s.features == f)].sort_values("angle")
    axes[0].errorbar(d.angle, d["mean"], yerr=d.sd_across_seeds, color=c, marker="o", ms=2.5, lw=1.3, capsize=1.5, label=lab)
axes[0].axhline(50, color="gray", ls=":", lw=0.8)
axes[0].set_xticks([0, 30, 60, 90]); axes[0].set_ylim(36, 85)
axes[0].set_xlabel("Remount tilt (degrees)"); axes[0].set_ylabel("Balanced accuracy (%)")
axes[0].set_title("A. LR, 8 participants", fontsize=7.5, loc="left")
axes[0].legend(frameon=False, fontsize=5.5, loc="lower left", handlelength=1.4)
subs = sorted(p.subject.unique()); yy = np.arange(len(subs))[::-1]
for f, off in [("Per-axis", -0.15), ("Per-axis + rotation-augmented training", 0.15)]:
    q = p[p.features == f].set_index("subject").loc[subs]
    axes[1].hlines(yy + off, q["90 deg"], q["0 deg"], color="#d5dde2", lw=1.6)
    axes[1].scatter(q["0 deg"], yy + off, color=GRAY, s=6, zorder=3)
    axes[1].scatter(q["90 deg"], yy + off, color=LAB[f][1], s=6, zorder=3)
axes[1].axvline(50, color="gray", ls=":", lw=0.8)
axes[1].set_yticks(yy); axes[1].set_yticklabels(subs, fontsize=6); axes[1].set_xlim(45, 92)
axes[1].set_xlabel("BA (%): gray 0, color 90 degrees"); axes[1].set_title("B. Each participant", fontsize=7.5, loc="left")
fig.tight_layout(w_pad=0.6); fig.savefig(OUT / "fig4_remount.png", bbox_inches="tight"); plt.close(fig)

# ---------- Figure 5: cue trade-off map ----------
fa_t = ROOT / "analysis" / "tables"
sm = pd.read_csv(fa_t / "subject_metrics.csv"); sm = sm[sm.window_s == 4]
fz = ~sm.subject.isin(["S04", "S10"])
def pt(model, sensors):
    d = sm[(sm.model == model) & (sm.sensors == sensors)]
    return d[fz.loc[d.index]].event_sensitivity.mean() * 100, d.false_cues_per_available_minute.mean()
eng = pd.read_csv(fa_t / "engineering_summary.csv").set_index(["model", "condition"])
dec = pd.read_csv(ROOT / "Depth_Analyses" / "decoder_cue_replay.csv", index_col=0)
points = [("Freeze-index threshold\n(Bächlin-style baseline)", *pt("FI-fixed", 1), GRAY, "s"),
          ("LDA, combined", *pt("LDA", 3), TEAL, "o"),
          ("LR, combined", *pt("LR", 3), SLATE, "o"),
          ("LDA, cue-aware tuning", eng.loc[("LDA-cue-aware", "original"), "event_sensitivity"] * 100,
           eng.loc[("LDA-cue-aware", "original"), "false_cues_per_available_minute"], TEAL, "D"),
          ("Cue-aware + trunk outage", eng.loc[("LDA-cue-aware", "trunk_dropout_20pct"), "event_sensitivity"] * 100,
           eng.loc[("LDA-cue-aware", "trunk_dropout_20pct"), "false_cues_per_available_minute"], "#7cc4c9", "D"),
          ("CNN as decoder", dec.loc["CNN decoder (end-to-end)", "event_coverage_%"],
           dec.loc["CNN decoder (end-to-end)", "false_cues_per_min"], ORANGE, "^")]
fig, ax = plt.subplots(figsize=(3.45, 2.15), dpi=300)
offs = {0: (1, -12), 1: (-5, 6), 2: (5, -2), 3: (6, 0), 4: (5, -7), 5: (-4, 5)}
for i, (lab, x, yv, c, m) in enumerate(points):
    ax.scatter(yv, x, color=c, marker=m, s=26, zorder=3, edgecolor="white", lw=0.5)
    ha = "right" if offs[i][0] < 0 else "left"
    ax.annotate(lab, (yv, x), xytext=offs[i], textcoords="offset points", fontsize=5.5, ha=ha, va="center")
ax.annotate("", xy=(eng.loc[("LDA-cue-aware", "original"), "false_cues_per_available_minute"], 65.6),
            xytext=(eng.loc[("LDA-frequency", "original"), "false_cues_per_available_minute"] - 0.1, 78.6),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.8, ls="--"))
ax.set_xlabel("False cues per available minute (lower is better)")
ax.set_ylabel("Freezes cued (%, higher is better)"); ax.set_xlim(0, 6.2); ax.set_ylim(45, 88)
fig.tight_layout(); fig.savefig(OUT / "fig5_tradeoff.png", bbox_inches="tight"); plt.close(fig)
print("figures written to", OUT)
