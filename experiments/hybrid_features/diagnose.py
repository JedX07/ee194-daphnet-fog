"""Post-hoc S09/S05 diagnostics. Never fit models or change operating thresholds.

Requires trusted local model/prediction artifacts from run.py. Published outputs
are aggregate tables/plots; individual timelines and event rows remain local.
"""
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from run import ROOT, inputs, evaluate
from fog_analysis import load_data
from reference_cnn import EvaluationCNN, encode_windows

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "diagnostics"
LOCAL = OUT / "local"
MODELS = ["Handcrafted", "CNN", "Hybrid"]
COLORS = dict(Handcrafted="#536878", CNN="#bd6135", Hybrid="#198477")
SEEDS = [2026, 2027, 2028]
SUBJECTS = ["S09", "S05"]


def event_rows(predictions, events, choices, subject, seed):
    rows = []
    for event_id, event in events[events.subject == subject].iterrows():
        windows = predictions[(predictions.run == event.run) &
                              (predictions.time >= event.onset) & (predictions.time < event.offset)]
        assert windows.y.eq(1).all()
        for name in MODELS:
            positive = windows[windows[f"{name}_LR_prediction"] == 1]
            rows.append(dict(subject=subject, seed=seed, event_id=event_id, run=event.run,
                onset=event.onset, offset=event.offset, duration=event.duration,
                model=name, available=bool(len(windows)), detected=bool(len(positive)),
                available_windows=len(windows), positive_windows=len(positive),
                first_positive_latency_s=positive.time.iloc[0] - event.onset if len(positive) else np.nan))
    return rows


def timeline(predictions, events, choices, subject, run, limits, destination):
    fig, axes = plt.subplots(3, 1, figsize=(13, 6), sharex=True, sharey=True)
    data = predictions[predictions.run == run]
    for ax, name in zip(axes, MODELS):
        # Break lines at quality/annotation boundaries instead of joining gaps.
        for _, block in data.groupby("block", sort=False):
            ax.plot(block.time, block[f"{name}_LR_score"], color=COLORS[name], lw=.8)
        ax.axhline(choices[name]["threshold"], color="black", ls="--", lw=.9,
                   label=f"Fixed threshold {choices[name]['threshold']:.2f}")
        for e in events[events.run == run].itertuples():
            ax.axvspan(e.onset, e.offset, color="#c84242", alpha=.13)
        ax.set(ylabel=f"{name}\nLR score", ylim=(-.03, 1.03), xlim=limits)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Recording time (seconds); shaded intervals = annotated freezing")
    fig.suptitle(f"{subject} / {run}: unchanged predictions, seed 2026")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    # Do not silently diagnose a different dataset or training implementation.
    for path, expected in protocol["hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    raw, hand, meta = inputs()
    events = pd.read_csv(ROOT / "analysis/tables/annotated_events.csv")
    _, _, original_events, _ = load_data(write=False)
    pd.testing.assert_frame_equal(events, original_events, check_dtype=False)
    window_rows, distribution_rows, roc_rows, matched_rows, episodes, fp_rows = [], [], [], [], [], []
    cases = {}
    with threadpool_limits(limits=2):
        for subject in SUBJECTS:
            fold = next(f for f in protocol["folds"] if f["test"] == subject)
            va = meta.subject.isin(fold["validation"]).to_numpy()
            te = meta.subject.eq(subject).to_numpy()
            for seed in SEEDS:
                folder = RESULTS / str(seed) / subject
                predictions = pd.read_csv(folder / "predictions.csv.gz")
                np.testing.assert_array_equal(predictions.y, meta.loc[te, "y"])
                np.testing.assert_allclose(predictions.time, meta.loc[te, "time"])
                assert predictions.run.tolist() == meta.loc[te, "run"].tolist()
                cnn = EvaluationCNN().eval()
                cnn.load_state_dict(torch.load(folder / "cnn.pt", map_location="cpu", weights_only=True))
                for p in cnn.parameters():
                    p.requires_grad_(False)
                norm = np.load(folder / "normalization.npz")
                trained = dict(model=cnn, mean=norm["mean"], std=norm["std"])
                zv, zt = encode_windows(trained, raw[va]), encode_windows(trained, raw[te])
                features = dict(Handcrafted=(hand[va], hand[te]), CNN=(zv, zt),
                    Hybrid=(np.concatenate([hand[va], zv], axis=1), np.concatenate([hand[te], zt], axis=1)))
                choices = {name: joblib.load(folder / f"{name}_decoders.joblib")["LR"] for name in MODELS}
                hand_fpr = float((predictions.loc[predictions.y == 0, "Handcrafted_LR_prediction"] == 1).mean())
                for name in MODELS:
                    choice = choices[name]
                    validation_score = choice["pipeline"].predict_proba(features[name][0])[:, 1]
                    test_score = choice["pipeline"].predict_proba(features[name][1])[:, 1]
                    np.testing.assert_allclose(test_score, predictions[f"{name}_LR_score"], rtol=1e-6, atol=1e-7)
                    np.testing.assert_array_equal(test_score >= choice["threshold"], predictions[f"{name}_LR_prediction"])
                    # Validation rows are per participant, not pooled across people.
                    for split, people, y, score in [
                            ("validation", meta.loc[va, "subject"].to_numpy(), meta.loc[va, "y"].to_numpy(), validation_score),
                            ("test", predictions.subject.to_numpy(), predictions.y.to_numpy(), test_score)]:
                        for person in np.unique(people):
                            mask = people == person
                            window_rows.append(dict(held_out=subject, seed=seed, model=name, split=split,
                                participant=person, threshold=choice["threshold"], parameter=choice["parameter"],
                                **evaluate(y[mask], score[mask], choice["threshold"])))
                            for label in [0, 1]:
                                values = score[mask & (y == label)]
                                q = np.quantile(values, [.1, .25, .5, .75, .9])
                                distribution_rows.append(dict(held_out=subject, seed=seed, model=name,
                                    split=split, participant=person, label=label, count=len(values),
                                    q10=q[0], q25=q[1], median=q[2], q75=q[3], q90=q[4],
                                    above_threshold=float((values >= choice["threshold"]).mean())))
                    fpr, tpr, _ = roc_curve(predictions.y, test_score, drop_intermediate=False)
                    roc_rows.extend(dict(subject=subject, seed=seed, model=name, fpr=f, tpr=t)
                                    for f, t in zip(fpr, tpr))
                    for label, budget in [("1%", .01), ("5%", .05), ("10%", .1), ("20%", .2),
                                          ("handcrafted_operating_FPR", hand_fpr)]:
                        matched_rows.append(dict(subject=subject, seed=seed, model=name,
                            budget_label=label, fpr_budget=budget, tpr=float(tpr[fpr <= budget + 1e-12].max())))
                    # Count false-positive windows near any episode boundary (within 4 s).
                    negative = predictions.y.to_numpy() == 0
                    near = np.zeros(len(predictions), dtype=bool)
                    for event in events[events.subject == subject].itertuples():
                        near |= ((predictions.run == event.run) & (predictions.time >= event.onset - 4) &
                                 (predictions.time < event.offset + 4)).to_numpy()
                    positive = test_score >= choice["threshold"]
                    fp_rows.append(dict(subject=subject, seed=seed, model=name,
                        fp_near_episode=int((negative & near & positive).sum()),
                        fp_far_from_episode=int((negative & ~near & positive).sum()),
                        negative_near=int((negative & near).sum()), negative_far=int((negative & ~near).sum())))
                episodes.extend(event_rows(predictions, events, choices, subject, seed))
                if seed == 2026:
                    cases[subject] = (predictions, choices)
                print(f"Verified fixed model predictions: {subject}, seed {seed}", flush=True)

    windows = pd.DataFrame(window_rows)
    distributions = pd.DataFrame(distribution_rows)
    rocs = pd.DataFrame(roc_rows)
    matched = pd.DataFrame(matched_rows)
    episode = pd.DataFrame(episodes)
    episode.to_csv(LOCAL / "episode_diagnostics.csv", index=False)
    aggregates, paired = [], []
    for (subject, seed), subset in episode.groupby(["subject", "seed"]):
        for name, e in subset.groupby("model"):
            aggregates.append(dict(subject=subject, seed=seed, model=name, total_episodes=len(e),
                observable_episodes=int(e.available.sum()), detected_episodes=int(e.detected.sum()),
                median_first_positive_latency_s=e.first_positive_latency_s.median()))
        det = subset.pivot(index="event_id", columns="model", values="detected")
        paired.append(dict(subject=subject, seed=seed, both_detect=int((det.Handcrafted & det.Hybrid).sum()),
            hybrid_only=int((~det.Handcrafted & det.Hybrid).sum()),
            handcrafted_only=int((det.Handcrafted & ~det.Hybrid).sum()), neither=int((~det.Handcrafted & ~det.Hybrid).sum())))

    # First-positive latency compared only on episodes detected by both systems.
    latencies = []
    for (subject, seed), subset in episode.groupby(["subject", "seed"]):
        p = subset.pivot(index="event_id", columns="model", values="first_positive_latency_s")
        common = p[["Handcrafted", "Hybrid"]].dropna()
        latencies.append(dict(subject=subject, seed=seed, common_detected_episodes=len(common),
            median_hybrid_minus_handcrafted_latency_s=(common.Hybrid - common.Handcrafted).median()))
    tables = dict(window_metrics=windows, score_quantiles=distributions, matched_fpr=matched,
                  episode_summary=pd.DataFrame(aggregates), episode_pairs=pd.DataFrame(paired),
                  common_episode_latency=pd.DataFrame(latencies), false_positive_location=pd.DataFrame(fp_rows))
    for name, frame in tables.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    for row in tables["episode_pairs"].itertuples():
        counts = tables["episode_summary"].query("subject == @row.subject and seed == @row.seed").set_index("model")
        assert row.both_detect + row.handcrafted_only == counts.loc["Handcrafted", "detected_episodes"]
        assert row.both_detect + row.hybrid_only == counts.loc["Hybrid", "detected_episodes"]
        assert row.both_detect + row.hybrid_only + row.handcrafted_only + row.neither == counts.loc["Hybrid", "total_episodes"]
    for row in tables["false_positive_location"].itertuples():
        w = windows[(windows.held_out == row.subject) & (windows.seed == row.seed) &
                    (windows.model == row.model) & (windows.split == "test")].iloc[0]
        assert row.fp_near_episode + row.fp_far_from_episode == w.fp

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, subject in zip(axes, SUBJECTS):
        for name in MODELS:
            for i, seed in enumerate(SEEDS):
                r = rocs[(rocs.subject == subject) & (rocs.model == name) & (rocs.seed == seed)]
                ax.plot(r.fpr, r.tpr, color=COLORS[name], alpha=.6, lw=1.2, label=name if i == 0 else None)
                w = windows[(windows.held_out == subject) & (windows.model == name) &
                            (windows.seed == seed) & (windows.split == "test")].iloc[0]
                ax.scatter(1 - w.specificity, w.sensitivity, color=COLORS[name], s=24)
        ax.set(title=subject, xlabel="False-positive window rate", ylabel="Sensitivity", xlim=(0, .25), ylim=(0, 1.02))
        ax.grid(alpha=.2)
    axes[0].legend(loc="lower right")
    fig.suptitle("LR: ROC curves across three seeds; dots = unchanged validation-selected thresholds")
    fig.tight_layout()
    fig.savefig(OUT / "roc_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for row, subject in enumerate(SUBJECTS):
        for col, name in enumerate(["Handcrafted", "Hybrid"]):
            ax = axes[row, col]
            d = distributions[(distributions.held_out == subject) & (distributions.model == name) & (distributions.seed == 2026)]
            people = list(d[d.split == "validation"].participant.unique()) + [subject]
            for i, person in enumerate(people):
                for label, color, dx in [(0, "#536878", -.12), (1, "#c84242", .12)]:
                    r = d[(d.participant == person) & (d.label == label)].iloc[0]
                    ax.vlines(i + dx, r.q10, r.q90, color=color, alpha=.5, lw=2)
                    ax.vlines(i + dx, r.q25, r.q75, color=color, lw=7)
                    ax.scatter(i + dx, r['median'], color="white", edgecolor=color, s=25,
                               label=("Non-freezing" if label == 0 else "Freezing") if i == 0 else None)
            threshold = windows[(windows.held_out == subject) & (windows.model == name) & (windows.seed == 2026)].threshold.iloc[0]
            ax.axhline(threshold, color="black", ls="--", label="Selected threshold")
            ax.set(title=f"{subject} fold / {name} / threshold {threshold:.2f}", xticks=range(len(people)),
                   xticklabels=[f"{p}\n{'test' if p == subject else 'validation'}" for p in people],
                   ylabel="LR score", ylim=(-.03, 1.03))
    fig.suptitle("Score transfer, seed 2026: median, interquartile range and 10–90% range")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .05, 1, .97))
    fig.savefig(OUT / "score_transfer.png", dpi=180)
    plt.close(fig)

    for subject, (predictions, choices) in cases.items():
        for run, recording in predictions.groupby("run"):
            timeline(predictions, events, choices, subject, run, (recording.time.min(), recording.time.max()), LOCAL / f"{run}_full.png")
        e = episode[(episode.subject == subject) & (episode.seed == 2026)]
        p = e.pivot(index="event_id", columns="model", values="detected")
        chosen = p.index[(p.Hybrid & ~p.Handcrafted) if subject == "S09" else (p.Handcrafted & ~p.Hybrid)]
        if len(chosen):
            event = events.loc[chosen].sort_values(["duration", "onset"], ascending=[False, True]).iloc[0]
            timeline(predictions, events, choices, subject, event.run,
                     (event.onset - 10, event.offset + 10), LOCAL / f"{subject}_example.png")

    (OUT / "verification.json").write_text(json.dumps(dict(status="passed", cases=6,
        refitted_models=0, changed_thresholds=0, input_hashes_checked=True,
        checks=["Reconstructed predictions match all saved scores and decisions",
                "Prediction window IDs and labels match reconstructed inputs",
                "Episode windows lie within original annotated freezing intervals",
                "Saved event annotations match events regenerated from raw data",
                "Paired episode counts reconcile with totals",
                "Near and far false positives reconcile with confusion matrices"],
        interpretation="Post-hoc diagnostics on two selected test participants, not independent validation",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
    print("\nTEST METRICS\n", windows[windows.split == "test"].groupby(["held_out", "model"])[
        ["balanced_accuracy", "sensitivity", "specificity", "roc_auc"]].mean().to_string())
    print("\nMATCHED FPR\n", matched.groupby(["subject", "budget_label", "model"]).tpr.mean().unstack().to_string())
    print("\nEPISODES\n", tables["episode_summary"].to_string(index=False))
    print("\nPAIRS\n", tables["episode_pairs"].to_string(index=False))
    print("\nLATENCY\n", tables["common_episode_latency"].to_string(index=False))


if __name__ == "__main__":
    main()
