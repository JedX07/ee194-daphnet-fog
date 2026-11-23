# Data-quality correction

The primary analysis now applies quality gates **before** any low-pass filter, window or feature calculation. Original source files are unchanged. Historical comparison values are preserved in `tables/quality_fix_comparison.csv`; obsolete full snapshots have been removed and are not needed to reproduce the current project. Prior results are superseded by the corrected outputs.

1. Within annotated experiment time, reject a sample if any sensor has all three axes exactly zero, or any axis exceeds 8,000 mg in absolute value.
2. Apply one common mask across all three sensors to every configuration. Thus different sensor counts use the same quality-controlled exposure; this deliberately sacrifices usable ankle-only data when another sensor is unavailable.
3. Split at each rejected interval. Never concatenate across gaps, interpolate a long outage, clip amplitudes or carry filter state across rejected samples.
4. Reinitialize the causal fourth-order 20-Hz low-pass filter at each valid segment, allow one second of settling, and require a complete trailing window. Cue persistence/cooldown state resets at the same segment boundary.
5. Keep the **original 237 events and their original boundaries** for evaluation. Events spanning a quality gap are not split, relabeled or dropped; missed/unobservable events remain in the denominator.

The 8-g cutoff is a conservative analysis heuristic supported by locally observed abrupt, repeated large-value bursts returning to their prior signal level. It is **not a verified hardware limit** and was not selected to maximize accuracy. A full nested refit at 16 g, with the same all-zero rejection rule, measures sensitivity to that choice. Both policies were introduced after the original results were inspected and require independent validation.

## What was excluded

- Total annotated experiment exposure: 297.092 min.
- Rejected unique samples: 45,625, or 11.882 min.
- Exposure passing the sample quality gate: 285.211 min.
- Rejected freezing samples: 0.
- S03R03: the entire annotated portion is unavailable because its thigh sensor is all zero.
- S10R01: partial thigh and trunk dropouts are rejected, along with flagged amplitude bursts.

`tables/quality_flags.csv` identifies each rejected sensor interval and reason. `tables/quality_coverage.csv` counts unique affected samples without double-counting simultaneous sensor failures. `tables/annotation_blocks.csv` preserves original experiment blocks; `tables/valid_blocks.csv` contains the usable subsegments and their original-block mapping.

## Coverage-aware scoring

Classification metrics use only valid decisions. Each decision contributes exposure from its endpoint until the next 0.5-s update or the segment end, whichever comes first. Primary false-cue burden divides by this **decision-available time**, excluding dropouts, settling and window startup. Total-annotated-time rates are retained as separately named secondary columns. Original event denominators are retained regardless of availability; coverage is reported alongside all-event sensitivity.

- LDA, 4 s / 3 sensors: decision coverage 93.8%; balanced accuracy 0.831; macro all-event sensitivity 0.784; pooled false cues per available minute 3.797.
- LR, 4 s / 3 sensors: decision coverage 93.8%; balanced accuracy 0.820; macro all-event sensitivity 0.782; pooled false cues per available minute 4.511.

Before/after accuracy differences reflect changed training data and eligible test windows; they are not a paired comparison on identical windows and do not establish a performance gain.
