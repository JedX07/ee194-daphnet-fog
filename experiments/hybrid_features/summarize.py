"""Verify saved evidence, then generate tables, figures and a results report."""
import ast
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import ROOT, evaluate

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def verify():
    assert (OUT / "COMPLETE.json").exists(), "Experiment is not complete"
    protocol = json.loads((OUT / "protocol.json").read_text())
    for path, expected in protocol["hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    # Ensure copied definitions still exactly match the reference notebook AST.
    notebook = json.loads((ROOT / "CNN+LDA:LR_Analysis/CNN_Regularized_and_Results.ipynb").read_text())
    ref = {}
    for i in [38, 39, 40]:
        for node in ast.parse("".join(notebook["cells"][i]["source"])).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                ref[node.name] = ast.dump(node)
    for node in ast.parse((HERE / "reference_cnn.py").read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assert ast.dump(node) == ref[node.name], node.name
    all_rows = []
    for seed in protocol["seeds"]:
        total = 0
        for fold in protocol["folds"]:
            folder = OUT / str(seed) / fold["test"]
            predictions = pd.read_csv(folder / "predictions.csv.gz")
            rows = pd.read_csv(folder / "metrics.csv", dtype={"parameter": str})
            assert len(rows) == 6 and set(predictions.subject) == {fold["test"]}
            total += len(predictions)
            for row in rows.itertuples():
                stem = f"{row.features}_{row.decoder}"
                score = predictions[f"{stem}_score"].to_numpy()
                np.testing.assert_array_equal(predictions[f"{stem}_prediction"], score >= row.threshold)
                metrics = evaluate(predictions.y.to_numpy(), score, row.threshold)
                for key, value in metrics.items():
                    np.testing.assert_allclose(getattr(row, key), value, atol=1e-12, equal_nan=True)
                grid = pd.read_csv(folder / f"{row.features}_validation.csv")
                best = grid[grid.decoder == row.decoder].sort_values("validation_BA", ascending=False, kind="stable").iloc[0]
                assert str(best.parameter) == str(row.parameter)
                np.testing.assert_allclose([best.threshold, best.validation_BA], [row.threshold, row.validation_BA])
            all_rows.append(rows)
        assert total == 33486
    metrics = pd.concat(all_rows, ignore_index=True)
    assert len(metrics) == len(protocol["seeds"]) * 60
    assert metrics.loc[metrics.subject.isin(["S04", "S10"]), "balanced_accuracy"].isna().all()
    assert metrics.loc[~metrics.subject.isin(["S04", "S10"]), "balanced_accuracy"].notna().all()
    # Baseline is deterministic, repeated only to keep each seed's table self-contained.
    base = metrics[metrics.features == "Handcrafted"]
    assert base.groupby(["subject", "decoder"]).balanced_accuracy.nunique().max() == 1
    saved = pd.read_csv(OUT / "all_metrics.csv", dtype={"parameter": str})
    pd.testing.assert_frame_equal(saved, metrics, check_dtype=False)
    (OUT / "verification.json").write_text(json.dumps(dict(status="passed", rows=len(metrics),
        prediction_windows=33486 * len(protocol["seeds"]), checks=[
            "Code and dataset hashes match the executed protocol",
            "Reference functions match original notebook", "All requested folds and seeds complete",
            "Metrics independently recomputed from saved predictions", "Thresholded predictions match scores",
            "Selected settings maximize saved validation grids with original tie breaking",
            "No-freezing participants excluded from BA", "Handcrafted baseline identical across seeds"],
        training_time_assertions=["Disjoint participant splits", "Training-only scaler means and counts",
                                  "Frozen encoder", "Matched window counts and feature shapes"]), indent=2))
    return metrics


def table(frame, digits=2):
    rows = [[str(c) for c in frame.columns]]
    for values in frame.itertuples(index=False, name=None):
        rows.append([f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in values])
    return "\n".join(["| " + " | ".join(rows[0]) + " |",
                     "| " + " | ".join(["---"] * len(rows[0])) + " |"] +
                    ["| " + " | ".join(row) + " |" for row in rows[1:]])


def main():
    metrics = verify()
    cols = ["balanced_accuracy", "sensitivity", "specificity", "roc_auc"]
    seed_summary = metrics.groupby(["seed", "features", "decoder"])[cols].mean().reset_index()
    seed_summary.to_csv(OUT / "seed_summary.csv", index=False)
    # Average within each participant before summarizing: seeds are NOT extra people.
    participant = metrics.groupby(["subject", "features", "decoder"])[cols].mean().reset_index()
    participant.to_csv(OUT / "participant_seed_mean.csv", index=False)
    summary = participant.groupby(["features", "decoder"])[cols].mean().reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    paired = participant.pivot(index=["subject", "decoder"], columns="features", values="balanced_accuracy").dropna()
    paired["hybrid_minus_handcrafted_pp"] = 100 * (paired.Hybrid - paired.Handcrafted)
    paired["hybrid_minus_cnn_pp"] = 100 * (paired.Hybrid - paired.CNN)
    paired.to_csv(OUT / "paired_participant_differences.csv")
    nofreeze = participant[participant.subject.isin(["S04", "S10"])].pivot(index=["subject", "decoder"], columns="features", values="specificity") * 100
    nofreeze.to_csv(OUT / "no_freezing_specificity_percent.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    order = ["Handcrafted", "CNN", "Hybrid"]
    colors = ["#536878", "#bd6135", "#198477"]
    for ax, decoder in zip(axes, ["LR", "LDA"]):
        p = paired.xs(decoder, level="decoder")
        x = np.arange(len(p))
        for i, (name, color) in enumerate(zip(order, colors)):
            ax.bar(x + (i - 1) * .25, 100 * p[name], .25, label=name, color=color)
        ax.set(xticks=x, xticklabels=p.index, ylim=(0, 100), title=decoder, xlabel="Held-out participant")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Balanced accuracy (%)")
    fig.suptitle("Matched feature comparison: mean of three training seeds")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(OUT / "participant_comparison.png", dpi=180)
    plt.close(fig)

    display = summary.copy()
    display[cols] *= 100
    display.columns = ["Features", "Decoder", "BA % (8 people)", "Sensitivity % (8)", "Specificity % (10)", "AUC × 100 (8)"]
    seed_ba = (seed_summary.pivot(index=["seed", "decoder"], columns="features", values="balanced_accuracy") * 100).reset_index()
    seed_ba["Hybrid minus handcrafted (pp)"] = seed_ba.Hybrid - seed_ba.Handcrafted
    lr = paired.xs("LR", level="decoder")
    delta = lr.hybrid_minus_handcrafted_pp.mean()
    improved = int((lr.hybrid_minus_handcrafted_pp > 0).sum())
    direction = "higher" if delta > 0 else "lower"
    largest = lr.hybrid_minus_handcrafted_pp.idxmax()
    largest_gain = lr.loc[largest, "hybrid_minus_handcrafted_pp"]
    other_delta = lr.drop(index=largest).hybrid_minus_handcrafted_pp.mean()
    report = f"""# Hybrid handcrafted + CNN experiment

[Follow-up: why hybrid LR helped S09 but hurt S05](DIAGNOSTICS.md).

[Follow-up: simulated cue comparison and runtime measurements](CUE_RUNTIME.md).

The hybrid LR model's participant-mean balanced accuracy was **{abs(delta):.2f} percentage points {direction}** than handcrafted LR, after averaging each participant across seeds 2026, 2027 and 2028. It improved {improved}/8 participants with both classes. This is an exploratory comparison, not evidence of clinical benefit or a population-level superiority claim.

## Question and design

Do the 32 original-CNN features add useful information to the 45 handcrafted features? Concatenate the aligned feature vectors into 77 dimensions, standardize using training data, then fit a fresh LR or LDA decoder. CNN-only and hybrid use the exact same frozen encoder within each fold/seed. The primary comparison is hybrid LR versus handcrafted LR; LDA is secondary.

Reuses the original CNN notebook's 33,486 windows (3,455 freezing), four-second trailing windows, 0.5-second stride, endpoint labels, quality gates, causal 20 Hz filtering, and one-second settling period. Each of ten folds has seven training, two validation and one test participant. Training fits CNN normalization, CNN weights, feature scalers and decoders. Validation selects CNN checkpoint, decoder regularization and threshold. Test labels never select settings. The original supervised CNN uses Adam, no dropout, at most 30 epochs and patience five. This study does not rerun the regularized CNN.

LR uses C in [0.01, 0.1, 1.0]; LDA shrinkage is auto or 0.1; thresholds run from 0.10 to 0.90 in steps of 0.05. These grids and their tie breaking are unchanged from the notebook. All three systems have the same selection budget.

## Results

{table(display)}

Balanced accuracy, sensitivity and AUC average eight participants with both classes. Specificity averages all ten. Seeds are averaged within participant first; 24 participant-seed observations are not treated as 24 independent participants.

### Each seed

{table(seed_ba)}

### Participant-level paired differences

{table(paired.reset_index()[['subject', 'decoder', 'hybrid_minus_handcrafted_pp', 'hybrid_minus_cnn_pp']])}

![Participant comparison](results/participant_comparison.png)

### Participants without freezing: specificity (%)

{table(nofreeze.reset_index())}

## Interpretation and limits

Hybrid LR improved the mean in each of the three seeds, while hybrid LDA remained below handcrafted LDA. The largest seed-averaged LR gain was {largest}: **+{largest_gain:.2f} percentage points**. The remaining seven eligible participants averaged **{other_delta:+.2f} points** relative to handcrafted LR. This descriptive, post-hoc breakdown shows that the overall gain is concentrated rather than broadly shared; it is not an alternative participant-selection rule. All eight remain in the primary result.

The result supports complementary predictive value for this particular LR pipeline on some participants, but does not establish general superiority. Performance alone cannot establish redundancy, overfitting, or a physiological mechanism. For participants without freezing, hybrid LR improved S04 specificity but worsened S10 specificity, so the tradeoff is also participant-dependent.

Only ten participants are available, and all three seeds reuse them and the same validation assignments. Overlapping windows are correlated. The existing CNN design was developed with earlier dataset results, so this remains exploratory. CPU/library differences can change learned weights and thresholds relative to the original Colab run; compare the contemporaneously rerun baselines, not unmatched historical scores. The project's main notebook uses a different nested protocol and its results are not interchangeable with this experiment. No cue-event, latency, or treatment-effect evaluation is performed here.

## Reproduce and inspect

From the repository root, install `experiments/hybrid_features/requirements-lock.txt` into a virtual environment, then run:

```sh
python experiments/hybrid_features/run.py --output /tmp/fog-hybrid-new-run
```

The runner refuses to overwrite an existing output directory. Default seeds are 2026, 2027, 2028. Published evidence includes protocol, code/data hashes, environment, all fold metrics, validation grids, training histories and the verification record. CNN weights, normalization arrays, fitted decoders and individual held-out window predictions were retained locally and excluded from the push following automatic approval review. A fresh run regenerates these files locally. Only load joblib artifacts you trust; metrics verification reads CSVs and does not unpickle them.

On the original complete local run, `python experiments/hybrid_features/summarize.py` recomputes metrics from saved predictions, checks validation selections and regenerates this report and plot. A fresh Git clone lacks the individual prediction files: to repeat that verification, move the bundled `results/` folder aside, run `python experiments/hybrid_features/run.py` with the default output, then run `summarize.py`. See `results/verification.json` for the checks performed before publication.

"""
    (HERE / "README.md").write_text(report)
    print(table(display))
    print(table(seed_ba))
    print(f"LR hybrid paired delta: {delta:.4f} pp; improved {improved}/8")


if __name__ == "__main__":
    main()
