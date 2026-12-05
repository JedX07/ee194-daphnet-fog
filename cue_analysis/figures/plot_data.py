"""Read the existing cue replay outputs and assemble the plotting tables."""
from pathlib import Path

import numpy as np
import pandas as pd


def load_plot_data(cue_root=None):
    """Return slide/report data without retraining or rerunning the controller.

    The example timeline is S06R01, seed 2026, recording time 792–832 s.
    Cue flags come from the saved full-recording replay before this crop.
    """
    root = (Path(cue_root) if cue_root is not None
            else Path(__file__).resolve().parent.parent)
    source_files = []

    def read(relative):
        path = (root / relative).resolve()
        source_files.append(path)
        return pd.read_csv(path)

    summary = read("results/summary.csv").set_index("condition")
    means = read("results/participant_means.csv")
    events = read("results/event_outcomes.csv.gz")
    paired = read("results/paired_episode_details.csv.gz")
    cues = read("results/cues.csv.gz")
    predictions = read("source_snapshot/predictions/2026/S06/predictions.csv.gz")
    metrics = read("source_snapshot/metrics.csv")
    annotations = read("source_snapshot/annotated_events.csv").reset_index(
        names="event_id")

    original = means[means.condition == "C"].set_index("subject").sort_index()
    transferred = means[means.condition == "D"].set_index("subject").sort_index()
    assert original.index.equals(transferred.index)
    participants = original[["n_seeds", "events", "available_minutes"]].rename(
        columns={"events": "original_events_per_seed",
                 "available_minutes": "available_minutes_per_seed"})
    for label, data in [("original", original), ("transferred", transferred)]:
        participants[f"{label}_false_cues_per_available_minute"] = (
            data.false_cues_per_available_minute)
        participants[f"{label}_episode_coverage_percent"] = 100 * data.event_sensitivity
        participants[f"{label}_mean_events_cued"] = data.events_detected
        participants[f"{label}_mean_false_cues"] = data.false_cues
    rate_old = participants.original_false_cues_per_available_minute
    rate_new = participants.transferred_false_cues_per_available_minute
    participants["false_rate_change_transferred_minus_original"] = rate_new - rate_old
    participants["coverage_change_percentage_points"] = (
        participants.transferred_episode_coverage_percent
        - participants.original_episode_coverage_percent)
    participants["false_rate_reduction_percent"] = 100 * (1 - rate_new / rate_old)
    participants = participants.reset_index()

    hybrid = events[events.condition.isin(["C", "D"])].copy()
    hybrid["duration_bin"] = np.where(hybrid.duration < 2, "<2 s", ">=2 s")
    by_seed = hybrid.groupby(["condition", "subject", "duration_bin", "seed"]).agg(
        events=("event_id", "size"), cued=("detected", "sum"))
    by_seed["coverage"] = by_seed.cued / by_seed.events
    by_person = by_seed.reset_index().groupby(["condition", "subject", "duration_bin"])
    assert by_person.events.nunique().eq(1).all()
    duration_people = by_person.agg(
        n_seeds=("seed", "nunique"), events_per_seed=("events", "first"),
        mean_events_cued=("cued", "mean"), coverage_fraction=("coverage", "mean")
    ).reset_index()
    duration_people["coverage_percent"] = 100 * duration_people.coverage_fraction
    duration_people["rule"] = duration_people.condition.map(summary.rule)
    duration = duration_people.groupby(["condition", "rule", "duration_bin"]).agg(
        n_participants=("subject", "nunique"), n_seeds=("n_seeds", "first"),
        events_per_seed=("events_per_seed", "sum"),
        mean_events_cued_per_seed=("mean_events_cued", "sum"),
        macro_coverage_percent=("coverage_percent", "mean")
    ).reset_index()
    duration["pooled_coverage_percent"] = (
        100 * duration.mean_events_cued_per_seed / duration.events_per_seed)

    labels = {"both": "Both rules", "old_only": "Original only",
              "new_only": "Transferred only", "neither": "Neither rule"}
    paired_hybrid = paired[paired.contrast == "D-C"]
    counts = paired_hybrid.groupby(["seed", "outcome"]).size()
    overlap_rows = []
    for seed, group in paired_hybrid.groupby("seed"):
        total = group.event_id.nunique()
        assert len(group) == total
        for outcome, label in labels.items():
            count = int(counts.get((seed, outcome), 0))
            overlap_rows.append({"seed": seed, "transition": label, "events": count,
                                 "original_events_per_seed": total,
                                 "percent_of_original_events": 100 * count / total})
    overlap = pd.DataFrame(overlap_rows)

    seed, subject, run = 2026, "S06", "S06R01"
    start, stop = 792.0, 832.0
    selected = predictions[(predictions.run == run)
                           & predictions.time.ge(start) & predictions.time.lt(stop)].copy()
    selected = selected.sort_values("time").reset_index(drop=True)
    threshold_rows = metrics[(metrics.seed == seed) & (metrics.subject == subject)
                             & (metrics.features == "Hybrid") & (metrics.decoder == "LR")]
    assert len(threshold_rows) == 1 and selected.block.nunique() == 1
    threshold = float(threshold_rows.iloc[0].threshold)
    event_crop = annotations[(annotations.run == run)
                             & annotations.offset.gt(start) & annotations.onset.lt(stop)]
    cue_crop = cues[(cues.seed == seed) & (cues.subject == subject)
                    & (cues.run == run) & cues.block.isin(selected.block.unique())
                    & cues.condition.isin(["C", "D"])
                    & cues.time.ge(start) & cues.time.lt(stop)].sort_values(
                        ["time", "condition"])
    event_ids = np.full(len(selected), -1, dtype=int)
    for event in event_crop.itertuples():
        inside = selected.time.ge(event.onset) & selected.time.lt(event.offset)
        event_ids[inside.to_numpy()] = event.event_id
    replay = pd.DataFrame({
        "seed": seed, "subject": subject, "run": run, "block": selected.block,
        "time_absolute_s": selected.time, "time_relative_s": selected.time - start,
        "hybrid_lr_score": selected.Hybrid_LR_score, "threshold": threshold,
        "positive_decision": selected.Hybrid_LR_prediction.astype(int),
        "annotated_freezing": (event_ids >= 0).astype(int), "event_id": event_ids,
        "original_cue": selected.time.isin(cue_crop.loc[cue_crop.condition == "C", "time"]).astype(int),
        "transferred_cue": selected.time.isin(cue_crop.loc[cue_crop.condition == "D", "time"]).astype(int),
    })
    assert np.array_equal(replay.positive_decision.astype(bool),
                          replay.hybrid_lr_score >= threshold)
    assert np.array_equal(replay.annotated_freezing, selected.y.astype(int))
    evidence = {
        "seed": seed, "subject": subject, "recording": run,
        "display_start_absolute_s": start, "display_end_absolute_s": stop,
        "display_duration_s": stop - start, "detector_threshold": threshold,
        "verification": {"decision_rows": len(replay)},
        "events": [{"event_id": int(e.event_id),
                    "onset_relative_s": e.onset - start,
                    "offset_relative_s": e.offset - start}
                   for e in event_crop.itertuples()],
        "cues": [{"condition": c.condition, "time_relative_s": c.time - start}
                 for c in cue_crop.itertuples()],
    }
    return {"summary": summary, "participants": participants,
            "duration": duration, "duration_people": duration_people,
            "overlap": overlap, "replay": replay, "evidence": evidence,
            "source_files": source_files}
