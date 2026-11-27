"""Frozen cue comparison and CPU single-decision benchmark; no model tuning."""
import hashlib
import io
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi
from threadpoolctl import threadpool_limits

from run import ROOT
from fog_analysis import FS, HOP, load_data, extract, feature_vector, evaluate, cues_for
from reference_cnn import EvaluationCNN

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "cue_runtime"
LOCAL = OUT / "local"
MODELS = ["Handcrafted", "CNN", "Hybrid"]
SAMPLES = 12
REPEATS = 5


def step(positive, timestamp, count, last):
    count = count + 1 if positive else 0
    cue = count >= 2 and timestamp - last >= 2.
    return count, timestamp if cue else last, cue


def replay_states(pred):
    """Independent streaming replay to verify the existing controller."""
    states, flags = [], []
    block, count, last = None, 0, -np.inf
    for r in pred.itertuples():
        if r.block != block:
            block, count, last = r.block, 0, -np.inf
        states.append((count, last))
        count, last, flag = step(r.prediction, r.time, count, last)
        flags.append(flag)
    actual = cues_for(pred)
    expected = pred.loc[flags, ["block", "time"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[["block", "time"]].reset_index(drop=True), expected, check_dtype=False)
    return states, np.asarray(flags)


def make_case(row, segments, recordings, sos):
    seg = segments.loc[row.block]
    data = recordings[seg.run][int(seg.lo):int(seg.hi)]
    end = int(np.searchsorted(data[:, 0], round(row.time * 1000))) + 1
    assert data[end - 1, 0] / 1000 == row.time and end >= FS + 4 * FS
    split = end - HOP
    x = data[:split, 1:10] / 1000.
    filtered, state = sosfilt(sos, x, axis=0, zi=sosfilt_zi(sos)[:, :, None] * x[0][None, None, :])
    return dict(new=data[split:end, :10].copy(), previous_time=int(data[split - 1, 0]),
                history=filtered[-(4 * FS - HOP):].copy(), state=state, time=row.time)


def decision(case, name, cnn, norm, choice, previous, sos):
    """Time actual incremental filtering, feature extraction, decoder and cue step.

    Inputs are an already acquired 32-sample raw chunk and existing filter/window
    state. No annotations enter this function. Disk I/O and acquisition excluded.
    """
    chunk = case["new"]
    sensors = chunk[:, 1:10].reshape(-1, 3, 3)
    if np.any(np.all(sensors == 0, axis=2)) or np.any(np.abs(sensors.astype(np.int64)) > 8000):
        raise ValueError("Benchmark chunk unexpectedly fails signal quality gate")
    if np.any(np.diff(np.r_[case["previous_time"], chunk[:, 0]]) > 32):
        raise ValueError("Benchmark chunk unexpectedly crosses a time gap")
    filtered, next_filter = sosfilt(sos, chunk[:, 1:10] / 1000., axis=0, zi=case["state"])
    window = np.concatenate([case["history"], filtered], axis=0)
    hand = feature_vector(window)[None, :] if name != "CNN" else None
    learned = None
    if name != "Handcrafted":
        raw = window.T[None, :, :].astype(np.float32)
        normalized = ((raw - norm["mean"]) / norm["std"]).astype(np.float32)
        learned = cnn.encoder(torch.from_numpy(normalized)).numpy()
    features = hand if name == "Handcrafted" else learned if name == "CNN" else np.concatenate([hand, learned], axis=1)
    score = float(choice["pipeline"].predict_proba(features)[0, 1])
    count, last, cue = step(score >= choice["threshold"], case["time"], *previous)
    return score, cue, next_filter, window[HOP:].copy(), count, last


def size_bytes(choice, cnn, norm, name):
    buf = io.BytesIO()
    joblib.dump(choice, buf, compress=0)
    decoder_bytes = buf.tell()
    encoder_bytes = normalization_bytes = 0
    if name != "Handcrafted":
        buf = io.BytesIO()
        torch.save(cnn.encoder.state_dict(), buf)
        encoder_bytes = buf.tell()
        buf = io.BytesIO()
        np.savez(buf, mean=norm["mean"], std=norm["std"])
        normalization_bytes = buf.tell()
    return dict(decoder_bytes=decoder_bytes, encoder_bytes=encoder_bytes,
                normalization_bytes=normalization_bytes,
                total_bytes=decoder_bytes + encoder_bytes + normalization_bytes)


def main():
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    for path, expected in protocol["hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    recordings, audit, events, segments = load_data(write=False)
    frame, _ = extract(recordings, segments, 4, save=False)
    assert len(frame) == 33486 and len(events) == 237
    sos = butter(4, 20, fs=FS, output="sos")
    segment_index = segments.set_index("block")
    subject_rows, event_rows, runtime_rows, size_rows = [], [], [], []
    timing_rows, latency_rows = [], []
    rng = np.random.default_rng(194)
    original_metrics = pd.read_csv(RESULTS / "all_metrics.csv")
    start = time.perf_counter()
    with threadpool_limits(limits=2), torch.inference_mode():
        for seed in protocol["seeds"]:
            for fold in protocol["folds"]:
                person = fold["test"]
                folder = RESULTS / str(seed) / person
                saved = pd.read_csv(folder / "predictions.csv.gz")
                meta = frame[frame.subject == person].reset_index(drop=True)
                pd.testing.assert_frame_equal(saved[["subject", "run", "block", "time", "y"]],
                    meta[["subject", "run", "block", "time", "y"]], check_dtype=False)
                ix = np.linspace(0, len(meta) - 1, SAMPLES, dtype=int)
                cases = {i: make_case(meta.iloc[i], segment_index, recordings, sos) for i in ix}
                cnn = EvaluationCNN().eval()
                cnn.load_state_dict(torch.load(folder / "cnn.pt", map_location="cpu", weights_only=True))
                norm = dict(np.load(folder / "normalization.npz"))
                choices, states, flags = {}, {}, {}
                for name in MODELS:
                    choice = joblib.load(folder / f"{name}_decoders.joblib")["LR"]
                    choices[name] = choice
                    p = meta[["subject", "run", "block", "reference_block", "time", "y", "coverage_s"]].copy()
                    p["model"], p["window_s"], p["sensors"] = name, 4, 3
                    p["probability"] = saved[f"{name}_LR_score"]
                    p["prediction"] = saved[f"{name}_LR_prediction"]
                    np.testing.assert_array_equal(p.prediction, p.probability >= choice["threshold"])
                    states[name], flags[name] = replay_states(p)
                    # The original evaluator expects the complete event table,
                    # including when this test person has no freezing episodes.
                    sr, er, cr = evaluate(p, events, audit)
                    er = er[er.subject == person].copy()
                    assert len(sr) == 1
                    if sr.events.iloc[0] == 0:
                        sr["balanced_accuracy"] = np.nan
                    ref = original_metrics[(original_metrics.seed == seed) & (original_metrics.subject == person) &
                        (original_metrics.features == name) & (original_metrics.decoder == "LR")].iloc[0]
                    for col in ["tp", "tn", "fp", "fn", "balanced_accuracy"]:
                        np.testing.assert_allclose(sr[col].iloc[0], ref[col], equal_nan=True)
                    for df in [sr, er, cr]:
                        df["seed"] = seed
                    subject_rows.append(sr)
                    event_rows.append(er)
                    cr.to_csv(LOCAL / f"{seed}_{person}_{name}_cues.csv.gz", index=False, compression="gzip")
                    size_rows.append(dict(seed=seed, subject=person, model=name, **size_bytes(choice, cnn, norm, name)))
                    for i in ix:
                        output = decision(cases[i], name, cnn, norm, choice, states[name][i], sos)
                        np.testing.assert_allclose(output[0], p.probability.iloc[i], rtol=1e-5, atol=1e-6)
                        assert output[1] == flags[name][i]
                    # Warm all execution paths before timing. Not a cold-start test.
                    for _ in range(2):
                        for i in ix:
                            decision(cases[i], name, cnn, norm, choice, states[name][i], sos)
                # Interleave models and windows to reduce model-order/time bias.
                jobs = [(name, i) for _ in range(REPEATS) for i in ix for name in MODELS]
                rng.shuffle(jobs)
                timings = {name: [] for name in MODELS}
                for name, i in jobs:
                    before = time.perf_counter_ns()
                    decision(cases[i], name, cnn, norm, choices[name], states[name][i], sos)
                    ms = (time.perf_counter_ns() - before) / 1e6
                    timings[name].append(ms)
                for name, values in timings.items():
                    runtime_rows.append(dict(seed=seed, subject=person, model=name, decisions=len(values),
                        median_ms=np.median(values), p95_ms=np.quantile(values, .95), max_ms=max(values),
                        over_500ms=int(np.sum(np.asarray(values) > 500))))
                    timing_rows.extend(dict(seed=seed, subject=person, model=name, milliseconds=v) for v in values)
                print(f"Verified cues and timed 180 decisions: seed {seed}, {person}", flush=True)

    subjects = pd.concat(subject_rows, ignore_index=True)
    episodes = pd.concat(event_rows, ignore_index=True)
    assert len(subjects) == 90 and len(episodes) == 237 * 3 * 3
    episodes.to_csv(LOCAL / "events.csv.gz", index=False, compression="gzip")
    subjects.to_csv(OUT / "subject_metrics.csv", index=False)
    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(OUT / "runtime_folds.csv", index=False)
    sizes = pd.DataFrame(size_rows)
    sizes.to_csv(OUT / "model_sizes.csv", index=False)
    times = pd.DataFrame(timing_rows)
    times.to_csv(LOCAL / "timings.csv", index=False)
    fields = ["event_sensitivity", "false_cues_per_available_minute", "false_cues_per_minute",
              "median_latency_s", "cue_precision", "decision_coverage", "balanced_accuracy"]
    participant = subjects.groupby(["subject", "model"])[fields].mean().reset_index()
    participant.to_csv(OUT / "participant_seed_mean.csv", index=False)
    summary = participant.groupby("model")[fields].mean()
    summary.to_csv(OUT / "summary.csv")
    seed_summary = subjects.groupby(["seed", "model"])[fields].mean()
    seed_summary.to_csv(OUT / "seed_summary.csv")
    pooled = subjects.groupby(["seed", "model"])[["events", "events_detected", "false_cues", "cues"]].sum()
    pooled["missed_events"] = pooled.events - pooled.events_detected
    pooled.to_csv(OUT / "pooled_counts.csv")
    subjects[subjects.events == 0].to_csv(OUT / "no_freezing_participants.csv", index=False)
    # Latency paired on the same episodes avoids comparing different detected subsets.
    for (seed, subject), e in episodes.groupby(["seed", "subject"]):
        p = e.pivot(index=["run", "block", "onset", "offset"], columns="model", values="latency_s")
        common = p[["Handcrafted", "Hybrid"]].dropna()
        latency_rows.append(dict(seed=seed, subject=subject, common_detected_events=len(common),
            median_hybrid_minus_handcrafted_s=(common.Hybrid - common.Handcrafted).median()))
    pd.DataFrame(latency_rows).to_csv(OUT / "common_episode_latency.csv", index=False)
    cost = times.groupby("model").milliseconds.agg(decisions="count", median_ms="median",
        p95_ms=lambda x: x.quantile(.95), max_ms="max")
    cost["over_500ms"] = times.assign(exceeded=times.milliseconds > 500).groupby("model").exceeded.sum()
    cost["model_KiB"] = sizes.groupby("model").total_bytes.mean() / 1024
    cost.to_csv(OUT / "runtime_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, field, label, factor in zip(axes,
        ["event_sensitivity", "false_cues_per_available_minute", "median_latency_s"],
        ["Episodes receiving a cue (%)", "False cues / available minute", "Mean participant median delay (s)"], [100, 1, 1]):
        ax.bar(MODELS, summary.loc[MODELS, field] * factor, color=["#536878", "#bd6135", "#198477"])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fixed cue policy: two positive decisions, 2-second cooldown")
    fig.tight_layout()
    fig.savefig(OUT / "cue_comparison.png", dpi=180)
    plt.close(fig)
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        cpu = platform.machine()
    (OUT / "protocol.json").write_text(json.dumps(dict(
        status="Frozen exploratory replay and warm CPU benchmark", seeds=protocol["seeds"],
        persistence=2, cooldown_s=2., reset="Every quality/annotation segment and recording boundary",
        thresholds="Unchanged validation-selected thresholds from original LR fits",
        primary_false_cue_denominator="Decision-available minutes; also report all annotated minutes",
        event_denominator="All original episodes, including unobservable/missed episodes",
        latency="First cue during annotation minus onset; missed episodes have no latency",
        benchmark=dict(samples_per_participant=SAMPLES, repeats=REPEATS, warmup_passes=2,
            hardware=cpu, platform=platform.platform(), threads=2, device="cpu",
            measured="Quality/gap checks, unit conversion, 32-sample causal filtering, window update, features, normalization, LR, cue step",
            excluded="Sensor acquisition, disk I/O, model loading, startup, physical actuator latency",
            model_size="Uncompressed serialized LR choice/scaler plus encoder weights and normalization if needed; no temporary CNN head or framework dependencies"),
        elapsed_seconds=time.perf_counter() - start,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
    (OUT / "verification.json").write_text(json.dumps(dict(status="passed", folds=30,
        model_fold_comparisons=90, timed_decisions=len(times), original_episodes=237,
        checks=["Data and original code hashes unchanged", "Saved windows/labels align with reconstructed metadata",
                "Window confusion matrices unchanged", "Independent streaming controller matches existing cue controller",
                "Timed incremental pipelines reproduce saved scores and cue decisions",
                "All original episodes retained", "No-freezing participants kept in false-cue outcomes"],
        refits=0, threshold_changes=0), indent=2))
    print("\nCUE SUMMARY\n", summary.to_string())
    print("\nCOUNTS\n", pooled.to_string())
    print("\nRUNTIME\n", cost.to_string())


if __name__ == "__main__":
    main()
