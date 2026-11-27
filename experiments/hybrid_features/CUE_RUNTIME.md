# Cue comparison and runtime measurements

**Hybrid LR reduced the participant-average false-cue rate by 27.1%, with almost unchanged participant-average episode detection and detected-episode delay. It did not detect more episodes overall.** All three implementations were comfortably below the 500 ms update interval in this warm CPU benchmark. These are retrospective replay results, not measurements of clinical benefit or wearable hardware performance.

## Frozen comparison

We reused the original handcrafted (45 features), CNN-only (32 features), and hybrid (77 features) LR models across ten held-out participants and three seeds. No retraining, threshold adjustment, or cue-policy tuning occurred.

Each model retained its own original validation-selected LR threshold. All used the existing `fog_analysis.cues_for` benchmark policy:

- Predictions arrive every 0.5 seconds from a four-second trailing window.
- A cue requires two consecutive positive predictions.
- After a cue, wait at least two seconds before another cue. Sustained positives can produce repeated cues; this is not a rising-edge-only rule.
- A negative prediction resets the positive count. The positive count and cooldown reset at every quality/annotation segment and recording boundary, matching the existing project implementation.
- Cues are emitted at the decision window's end. A cue counts toward an episode only if it falls within that episode's original annotation interval.
- All 237 original episodes remain in evaluation. Every episode had at least one retained prediction endpoint, but that does not guarantee a cue.

No model uses the test labels to select its cutoff or cue settings. The offline replay uses the dataset's existing valid-interval and quality segmentation. It is not a fully unannotated live-stream deployment test.

## Cue results

Seed results are averaged within each participant first. Event detection and delay then average the eight participants with freezing; false-cue rates average all ten participants, including S04 and S10. Delay is the **mean of each participant's median first-cue delay among detected episodes**, not a pooled median or an estimate for missed episodes.

| LR feature approach | Participant-average episodes cued | False cues / decision-available minute | Mean participant median cue delay |
| --- | --- | --- | --- |
| Handcrafted | **76.83%** | 5.49 | 1.400 s |
| CNN-only | 71.19% | 4.37 | 1.690 s |
| Hybrid | 76.50% | **4.00** | 1.397 s |

Hybrid versus handcrafted: **−0.33 percentage points** in participant-average episode detection, **−27.1%** in participant-average false cues per available minute, and essentially unchanged conditional delay. This is a descriptive tradeoff, not evidence of equivalence or statistical superiority. Four false cues per available minute still represents substantial simulated nuisance-cue burden; no acceptable user/clinical limit was established here.

![Fixed-policy cue comparison](results/cue_runtime/cue_comparison.png)

The primary false-cue denominator is the time represented by retained decision windows, using the original project's `coverage_s` convention. Mean participant decision coverage is 94.42% of annotated time. With **all annotated minutes** as the denominator, the corresponding rates are 5.23 (handcrafted), 4.07 (CNN) and 3.76 (hybrid). These rates include both freezing and non-freezing exposure in the denominator; the saved subject table also includes the non-freezing-minute rate. Do not compare rates that use different denominators.

### Total episode counts: a different weighting tells another part of the story

| Seed | Handcrafted cued / missed | CNN-only cued / missed | Hybrid cued / missed |
| --- | --- | --- | --- |
| 2026 | 187 / 50 | 166 / 71 | 178 / 59 |
| 2027 | 187 / 50 | 162 / 75 | 180 / 57 |
| 2028 | 187 / 50 | 154 / 83 | 175 / 62 |

Each row covers the same 237 episodes. Handcrafted cues 78.90% of all episodes when pooled, while hybrid cues 73.84–75.95%. The hybrid therefore misses **7–12 more episodes per seed**. Its nearly equal participant-average rate gives each participant equal weight, whereas pooled counts give greater weight to participants with many episodes. Both views matter, particularly because S05 has 66 episodes and loses detections with the hybrid.

### Participant differences remain

- **S09:** handcrafted cues 14/27 episodes; hybrid cues 22/27, 23/27 and 19/27 across seeds. The mean of participant median delays falls from 2.469 s to 1.495 s, but these detected subsets differ. Paired results on common detected episodes are saved separately.
- **S05:** handcrafted cues 56/66 episodes; hybrid cues only 43/66, 41/66 and 40/66. The hybrid's lower false-cue rate accompanies more missed freezing episodes.
- **S04, no freezing:** false cues decrease from 232 to an average of 61.3 across seeds; rates decrease from 6.77 to 1.79 per available minute.
- **S10, no freezing:** false cues increase from 35 to an average of 114.3; rates increase from 1.16 to 3.78 per available minute.

Thus the lower overall false-cue average does not mean every participant benefits. Fractional cue counts above are averages over seeds, not fractional individual cues.

The earlier S09/S05 diagnostic counted an episode if **any positive window** occurred during it. This experiment requires an **actual simulated cue after persistence and cooldown**. A positive window during freezing can fail to trigger a cue because the cooldown is active, so the counts differ legitimately.

Evidence: [participant outcomes](results/cue_runtime/subject_metrics.csv), [seed summary](results/cue_runtime/seed_summary.csv), [pooled counts](results/cue_runtime/pooled_counts.csv), [participants without freezing](results/cue_runtime/no_freezing_participants.csv), [latency on common detected episodes](results/cue_runtime/common_episode_latency.csv).

## Runtime and serialized inference size

We timed 12 evenly spaced decisions per held-out participant, for every seed and model, repeating each five times: **1,800 timed decisions per model; 5,400 total**. Two warmup passes preceded measurement. Model/window order was shuffled during measurement to reduce ordering bias. All models used the same selected windows and CPU conditions.

Each timed decision starts with an already acquired 32-sample raw acceleration chunk and existing filter/window state. Timing includes sample-quality/gap checks, unit conversion, causal filtering of the new samples, window-buffer update, feature extraction, CNN normalization/inference when used, LR scaling/prediction, thresholding, and the persistence/cooldown step. The implementation returns the updated state. Sampled scores and cue decisions were checked against the full saved predictions/replay.

| LR feature approach | Median processing time | 95th percentile | Largest observed time | Serialized inference components |
| --- | --- | --- | --- | --- |
| Handcrafted | **0.258 ms** | 0.302 ms | 0.438 ms | **2.90 KiB** |
| CNN-only | 0.280 ms | 0.323 ms | 0.519 ms | 19.46 KiB |
| Hybrid | 0.338 ms | 0.391 ms | 0.568 ms | 20.86 KiB |

All 5,400 measurements finished below the 500 ms decision interval. The hybrid adds about 0.080 ms to the median processing time compared with handcrafted. Here, computation was much shorter than the observed second-scale detection/cue delays.

Conditions: CPU on macOS 15.7.4 / arm64, two PyTorch threads and two BLAS threads, Python 3.9.6; exact chip model was not available in the recorded hardware field. Package versions are in the parent experiment's [environment record](results/environment.json). Timings are specific to this host, warm execution, sampled windows and session; they are not a hard real-time guarantee or a measurement on a wearable microcontroller.

**Processing time is not total detection delay.** The four-second window provides past context, the first decision after each segment reset requires the one-second settling interval plus a full window, updates arrive every half-second, and cue persistence/cooldown can delay or suppress cues. Disk I/O, acquisition/wireless transport, model loading/cold start, and physical actuator latency are excluded from the runtime benchmark. Replay cue timestamps are not shifted by the measured CPU time.

Model sizes are the uncompressed serialized LR pipeline/scaler and selection metadata, plus the frozen encoder weights and normalization arrays for CNN/hybrid. The temporary CNN training head is omitted. Sizes exclude source code, Python/PyTorch/scikit-learn dependencies, runtime buffers, and process memory; they are **not RAM measurements**.

Evidence: [runtime summary](results/cue_runtime/runtime_summary.csv), [fold timings](results/cue_runtime/runtime_folds.csv), [component sizes](results/cue_runtime/model_sizes.csv), [protocol](results/cue_runtime/protocol.json).

## Conclusion

The hybrid's higher window balanced accuracy translates into fewer false cues on average under the frozen cue policy, **not more freezing episodes cued overall**. Participant-average event detection remains almost the same, but the hybrid loses total episode detections and worsens outcomes for some people. Its extra processing cost is small on this computer.

The final submission can present this as a measurable detection-versus-false-cue tradeoff, with participant variability and computational feasibility. It should not claim that the hybrid is universally better, that it delivers clinically useful assistance, or that replay demonstrates a reduction in freezing. No actual feedback changes the prerecorded movement.

## Reproduce and verify

With the trusted local model/prediction artifacts from the base experiment:

```sh
python experiments/hybrid_features/cue_runtime.py
python experiments/hybrid_features/test_cue_runtime.py
python experiments/hybrid_features/verify_cue_runtime.py
```

A fresh clone contains the code and aggregate results, not the fitted models or individual prediction files. Rerun the base experiment locally first if those files are absent. The cue script regenerates only its own `results/cue_runtime/` outputs and does not refit models or change the original experiment results. Individual cue/event ledgers and raw timing records remain local in the ignored `results/cue_runtime/local/` folder.

Verification covered all 90 model/fold combinations, reconstructed window alignment and original confusion counts, an independent replay of the existing cue policy, agreement between timed incremental processing and saved scores/cues, all 237 original events, participant-first aggregation, and 5,400 timing measurements. Three targeted tests cover cooldown boundaries, segment resets, and a positive freezing window that cannot produce a cue during cooldown. [Verification record](results/cue_runtime/verification.json).
