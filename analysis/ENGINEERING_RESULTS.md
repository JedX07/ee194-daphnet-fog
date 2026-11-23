# Cue-aware engineering study and sensor stress tests

## Question and study status

Can a training-selected controller reduce nuisance cueing, and what sensitivity, delay and availability are sacrificed? This is an **exploratory extension** conducted after the original feature comparisons. The fixed architecture is frequency-domain LDA, four-second windows and all three sensors. The data still comprise ten laboratory participants; these experiments do not add participants or external validation.

## Training-only operating-point selection

Each outer fold reserves one participant. On the other nine, three grouped inner folds generate out-of-participant scores for LDA shrinkage `auto` and `0.1`. The inner grid jointly selects shrinkage, threshold (0.2–0.9 by 0.1, plus an explicitly silent 1.01 candidate), persistence (1/2/3 decisions) and cooldown (2/4/8 seconds). It maximizes participant-macro event sensitivity subject to mean false cues per available minute ≤ 2, breaking ties toward lower burden. The target is an illustrative engineering choice, not a clinically agreed requirement. All original training-participant events remain in the inner denominator. The selected pipeline is refitted on the nine training participants and tested once on the held-out participant. Fold membership, inner split membership, every candidate and the selected parameters are saved.

The reference is the independently reproduced frequency-domain LDA whose threshold optimizes inner balanced accuracy, followed by the original two-vote/two-second controller. Its original held-out scores were reproduced to numerical tolerance before comparison.

## Held-out trade-off

- Primary participant-macro false-cue burden: **4.14 → 1.69 per available minute** (59.2% reduction).
- Secondary pooled false-cue burden: **3.84 → 1.69 per available minute** (55.9% reduction).
- Participant-macro all-event sensitivity: **79.2% → 65.1%**.
- Mean participant median latency among detected episodes: **1.36 → 2.13 seconds**.
- Pooled decision coverage: **93.8%**, unchanged between the two original-input systems.
- Macro held-out false-cue rate: **1.69/min**. Individual participant rates reach **7.89/min**, so the mean inner constraint is not a guarantee for every new patient.

This is a measured trade-off, not an across-the-board improvement. Lower nuisance burden costs missed events and longer conditional latency. Even the quieter pooled setting corresponds to about **101 false cues per available hour**; reduction alone does not establish practical acceptability. The cue-aware system detects 22.9% of the 48 events shorter than two seconds. Paired intervals resample the same participants, condition on fitted folds and are exploratory; they do not establish clinical utility or include model-refitting uncertainty.

## Frozen-model sensor stress tests

Outer-test inputs alone are perturbed: (1) all triaxial sensors rotated 30° about the vertical axis, (2) all axes multiplied by 1.10, or (3) trunk axes forced to zero over the last 20% of annotated samples in each recording. Quality gating, segmentation, causal filtering, warmup and feature extraction are rerun on the altered raw inputs. Models, scaling, thresholds and controller parameters remain frozen. The original events are never removed. The implemented rotation mixes x/z and leaves the designated vertical y axis unchanged. A gravity vector aligned with y is therefore unchanged; arbitrary pitch/roll and gravitational projections are not tested. Rotation is a coordinate transform, not a full biomechanical model of sensor displacement. Trunk outage tests missing input, not removal and reattachment. Repeated physical remounting sessions and held-out session evaluation remain necessary. The fault schedules are illustrative simulations, not estimates of real fault prevalence.

Under the defined trunk outage, cue-aware macro all-event sensitivity becomes **52.0%** and decision coverage becomes **76.8%**. This exposes why accuracy measured only on retained windows can hide a system's unavailability. Abstention prevents classification of missing values but does not recover missed events or constitute validated fault repair.

## Engineering decision

Retain both frozen operating points for the research prototype: the classification-tuned reference prioritizes event detection; the cue-aware candidate provides a quantified lower-burden option for laboratory replay. A user-informed acceptable miss/false-cue/latency trade-off must be agreed before choosing a clinical operating point. A standalone low-sensor device also needs a separate availability study because these comparisons use a common three-sensor quality mask. Next steps are independent daily-living validation, target-device measurements and approved prospective evaluation of whether cueing helps walking.

## Reproducibility

`engineering_analysis.py` produces fold/grid audits, held-out stress predictions and outcome tables. `engineering_report.py` creates four figure sets and this interpretation. Tables: `engineering_summary.csv`, `engineering_subject_metrics.csv`, `engineering_fold_parameters.csv`, `engineering_inner_grid.csv`, `engineering_events.csv`, `engineering_paired.csv` and `engineering_event_duration.csv`. Model selection and simulated faults are disclosed, rather than inferred from favorable test results.
