"""Matched handcrafted / CNN / concatenated features; no test-set tuning."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi
from sklearn.metrics import confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fog_analysis import FS, HOP, feature_vector, load_data
from reference_cnn import train_fold_cnn, encode_windows, select_fold_decoders

CONFIG = dict(regularized=False, optimizer="Adam", learning_rate=.001, weight_decay=0.)


def inputs():
    recordings, audit, events, segments = load_data(write=False)
    sos = butter(4, 20, fs=FS, output="sos")
    raw, handcrafted, rows = [], [], []
    for segment in segments.itertuples():
        data = recordings[segment.run][segment.lo:segment.hi]
        acceleration = data[:, 1:10] / 1000.
        zi = sosfilt_zi(sos)[:, :, None] * acceleration[0][None, None, :]
        filtered, _ = sosfilt(sos, acceleration, axis=0, zi=zi)
        for end in range(FS + 4 * FS, len(data) + 1, HOP):
            window = filtered[end - 4 * FS:end]
            raw.append(window.T.astype(np.float32))
            handcrafted.append(feature_vector(window))
            rows.append(dict(subject=segment.subject, run=segment.run,
                             block=segment.block, time=data[end - 1, 0] / 1000.,
                             y=int(data[end - 1, -1] == 2)))
    raw, handcrafted, meta = np.stack(raw), np.stack(handcrafted), pd.DataFrame(rows)
    # Recorded counts in the original CNN notebook, checked before fitting.
    assert raw.shape == (33486, 9, 256)
    assert handcrafted.shape == (33486, 45) and meta.y.sum() == 3455
    assert np.isfinite(raw).all() and np.isfinite(handcrafted).all()
    assert not meta.duplicated(["run", "time"]).any()
    return raw, handcrafted, meta


def make_folds(meta):
    people = sorted(meta.subject.unique())
    eligible = set(meta.groupby("subject").y.nunique().loc[lambda s: s == 2].index)
    folds = []
    for i, person in enumerate(people):
        others = people[i + 1:] + people[:i]
        validation = [p for p in others if p in eligible][:2]
        training = [p for p in people if p not in validation + [person]]
        assert len(training) == 7 and len(validation) == 2
        assert not set(training) & set(validation + [person])
        folds.append(dict(test=person, validation=validation, training=training))
    return folds


def evaluate(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                sensitivity=sensitivity, specificity=specificity,
                balanced_accuracy=(sensitivity + specificity) / 2,
                roc_auc=roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan)


def run_fold(raw, hand, meta, fold, seed, out):
    folder = out / str(seed) / fold["test"]
    folder.mkdir(parents=True, exist_ok=False)
    masks = [meta.subject.isin(fold["training"]).to_numpy(),
             meta.subject.isin(fold["validation"]).to_numpy(),
             (meta.subject == fold["test"]).to_numpy()]
    tr, va, te = masks
    assert np.all(sum(m.astype(int) for m in masks) == 1)
    y = meta.y.to_numpy()
    print(f"\nSeed {seed}, test {fold['test']}, validation {fold['validation']}", flush=True)
    trained = train_fold_cnn(raw[tr], y[tr], raw[va], y[va], CONFIG, seed=seed)
    assert all(not p.requires_grad for p in trained["model"].parameters())
    ztr, zva = encode_windows(trained, raw[tr]), encode_windows(trained, raw[va])
    pd.DataFrame(trained["history"]).to_csv(folder / "training_history.csv", index=False)
    torch.save(trained["model"].state_dict(), folder / "cnn.pt")
    np.savez(folder / "normalization.npz", mean=trained["mean"], std=trained["std"])
    (folder / "training.json").write_text(json.dumps({k: trained[k] for k in
        ["seed", "best_epoch", "best_val_loss", "training_seconds", "device", "config"]}, indent=2))

    # All three systems are selected before the test representation is extracted.
    selected_all = {}
    for name, xtr, xva in [("Handcrafted", hand[tr], hand[va]),
                            ("CNN", ztr, zva),
                            ("Hybrid", np.concatenate([hand[tr], ztr], axis=1),
                             np.concatenate([hand[va], zva], axis=1))]:
        selected, grid = select_fold_decoders(xtr, y[tr], xva, y[va], meta.subject.to_numpy()[va])
        for choice in selected.values():
            scaler = choice["pipeline"][0]
            assert scaler.n_samples_seen_ == tr.sum()
            np.testing.assert_allclose(scaler.mean_, xtr.mean(axis=0, dtype=np.float64), atol=1e-12)
        grid.to_csv(folder / f"{name}_validation.csv", index=False)
        joblib.dump(selected, folder / f"{name}_decoders.joblib")
        selected_all[name] = selected

    zte = encode_windows(trained, raw[te])
    tests = dict(Handcrafted=hand[te], CNN=zte,
                 Hybrid=np.concatenate([hand[te], zte], axis=1))
    assert tests["Hybrid"].shape[1] == 77
    rows = []
    predictions = meta.loc[te].copy()
    for name, selected in selected_all.items():
        for decoder, choice in selected.items():
            score = choice["pipeline"].predict_proba(tests[name])[:, 1]
            assert np.isfinite(score).all()
            predictions[f"{name}_{decoder}_score"] = score
            predictions[f"{name}_{decoder}_prediction"] = (score >= choice["threshold"]).astype(int)
            rows.append(dict(seed=seed, subject=fold["test"], features=name, decoder=decoder,
                             parameter=choice["parameter"], threshold=choice["threshold"],
                             validation_BA=choice["validation_BA"],
                             **evaluate(y[te], score, choice["threshold"])))
    predictions.to_csv(folder / "predictions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    print(pd.DataFrame(rows)[["features", "decoder", "balanced_accuracy", "specificity"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/hybrid_features/results")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw, hand, meta = inputs()
    folds = make_folds(meta)
    provenance = [ROOT / "fog_analysis.py", ROOT / "fog_quality.py",
                  Path(__file__), Path(__file__).with_name("reference_cnn.py"),
                  *sorted((ROOT / "dataset").glob("*.txt"))]
    protocol = dict(seeds=args.seeds, folds=folds, config=CONFIG, window_seconds=4,
        stride_seconds=.5, label="last sample", primary="Hybrid LR minus Handcrafted LR",
        secondary="CNN-only LR and all LDA comparisons", n_windows=len(meta),
        freeze_windows=int(meta.y.sum()), status="Exploratory; no clinical/cue outcome claims",
        base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in provenance})
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (out / "environment.json").write_text(json.dumps(dict(python=platform.python_version(),
        platform=platform.platform(), device="cpu", threads=2,
        packages={p: importlib.metadata.version(p) for p in
                  ["numpy", "pandas", "scipy", "scikit-learn", "torch", "joblib", "matplotlib"]}), indent=2))
    meta.groupby("subject").y.agg(["count", "sum"]).to_csv(out / "participant_counts.csv")
    start = time.perf_counter()
    with threadpool_limits(limits=2):
        for seed in args.seeds:
            for fold in folds:
                run_fold(raw, hand, meta, fold, seed, out)
    metrics = pd.concat([pd.read_csv(p) for p in sorted(out.glob("*/*/metrics.csv"))], ignore_index=True)
    assert len(metrics) == len(args.seeds) * 10 * 6
    metrics.to_csv(out / "all_metrics.csv", index=False)
    (out / "COMPLETE.json").write_text(json.dumps(dict(seconds=time.perf_counter() - start,
                                                        rows=len(metrics)), indent=2))


if __name__ == "__main__":
    main()
