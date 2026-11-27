"""Reconcile saved cue ledgers, events, participant summaries and timings."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results/cue_runtime"


def main():
    protocol = json.loads((OUT / "protocol.json").read_text())
    script = Path(__file__).with_name("cue_runtime.py")
    assert hashlib.sha256(script.read_bytes()).hexdigest() == protocol["script_sha256"]
    subjects = pd.read_csv(OUT / "subject_metrics.csv")
    events = pd.read_csv(OUT / "local/events.csv.gz")
    timing = pd.read_csv(OUT / "local/timings.csv")
    summary = pd.read_csv(OUT / "summary.csv").set_index("model")
    runtime = pd.read_csv(OUT / "runtime_summary.csv").set_index("model")
    assert len(subjects) == 90 and len(events) == 237 * 9 and len(timing) == 5400
    for row in subjects.itertuples():
        cues = pd.read_csv(OUT / "local" / f"{row.seed}_{row.subject}_{row.model}_cues.csv.gz")
        e = events[(events.seed == row.seed) & (events.subject == row.subject) & (events.model == row.model)]
        assert len(cues) == row.cues and cues.y.eq(0).sum() == row.false_cues
        assert len(e) == row.events and int(e.detected.sum()) == row.events_detected
        assert not e.duplicated(["run", "block", "onset", "offset"]).any()
        assert cues.groupby("block").time.diff().dropna().ge(2).all()
        for event in e.itertuples():
            hit = cues[(cues.reference_block == event.block) &
                       (cues.time >= event.onset) & (cues.time < event.offset)]
            assert bool(event.detected) == (len(hit) > 0)
            expected = hit.time.min() - event.onset if len(hit) else np.nan
            np.testing.assert_allclose(event.latency_s, expected, equal_nan=True, atol=1e-10)
        if row.events == 0:
            assert np.isnan(row.event_sensitivity) and np.isnan(row.median_latency_s)
            assert np.isnan(row.balanced_accuracy)
        else:
            np.testing.assert_allclose(row.event_sensitivity, row.events_detected / row.events)
        np.testing.assert_allclose(row.false_cues_per_available_minute, row.false_cues / row.available_minutes)
    fields = list(summary.columns)
    reproduced = subjects.groupby(["subject", "model"])[fields].mean().groupby("model").mean()
    pd.testing.assert_frame_equal(summary, reproduced, check_dtype=False, atol=1e-10)
    for name, t in timing.groupby("model"):
        r = runtime.loc[name]
        assert len(t) == r.decisions == 1800
        assert t.milliseconds.gt(0).all() and np.isfinite(t.milliseconds).all()
        np.testing.assert_allclose([r.median_ms, r.p95_ms, r.max_ms],
                                  [t.milliseconds.median(), t.milliseconds.quantile(.95), t.milliseconds.max()])
        assert (t.milliseconds > 500).sum() == r.over_500ms
    checks = json.loads((OUT / "verification.json").read_text())
    checks["saved_evidence_verification"] = "passed"
    checks["saved_evidence_checks"] = ["Cue ledgers match subject counts and cooldown intervals",
        "Event detection and first-cue delays recomputed from cue timestamps",
        "All 237 events retained per seed/model", "Participant-first means reproduce summary",
        "Timing aggregates recomputed from 5400 measurements", "No-freezing handling verified"]
    (OUT / "verification.json").write_text(json.dumps(checks, indent=2))
    print("Saved-evidence verification passed: 90 model-folds, 2133 event evaluations, 5400 timings")


if __name__ == "__main__":
    main()
