# Wearable Accelerometer Detection of Freezing of Gait in Parkinson’s Disease

**Authors:** Tyler Jung, Misk, Jeddy Xu, Xixa Leka, Jiya Naik.

**Research manuscript draft — retrospective computational study.**

## Abstract

**Objective.** Evaluate whether wearable acceleration can identify ongoing freezing of gait in an unseen participant with Parkinson’s disease and support simulated assistance cues.

**Methods.** Seventeen Daphnet recordings from ten participants with Parkinson’s disease were analyzed using quality-gated, causally filtered ankle, thigh and trunk acceleration. LDA and L2-regularized logistic regression were evaluated with nested participant-separated validation. Time, frequency and combined features, a fixed freeze-index reference, cue-aware controller selection and defined sensor stresses were studied. Intervals resample participants conditional on the fitted models.

**Results.** The data contain 297.09 annotated minutes and 237 freeze episodes; freezing occupies 9.7% of annotated time. For the primary combined-feature, 4-s, three-sensor comparison, LDA achieved 83.1% balanced accuracy (95% interval 78.6%–88.0%) and LR 82.0% (77.6%–86.7%). The paired comparison did not establish a clear decoder advantage. Frequency-only LDA reached 83.7% in the exploratory feature comparison. Cue-aware spectral-LDA tuning reduced macro false cues from 4.14 to 1.69 per available minute while reducing macro event sensitivity from 79.2% to 65.1%.

**Conclusion.** Recognition accuracy, cue burden, missed events and availability must be evaluated jointly. The retrospective laboratory study does not establish clinical benefit or generalization to daily living.

## 1. Introduction

Freezing of gait in Parkinson’s disease motivates systems that infer movement state and issue assistance cues. The supplied Bächlin et al. preprint describes an accelerometer-based detection and auditory-cueing system [1]. This project examines the recognition and engineering questions defined in the supplied final proposal. It compares two interpretable classifiers and the supplied detector core under a participant-separated evaluation. It does not attempt to reproduce a treatment study.

<!-- MIDPOINT_START -->
### 1.1 Research problem and measured signals

This study examines freezing of gait, a temporary inability to continue walking, in people with Parkinson’s disease. The project asks whether ankle, thigh and trunk accelerometers can identify an ongoing annotated freeze in an unseen participant and support a simulated assistance cue. The opening figures show the measured signals and the composition of the data used to study that question. The classification target is freezing versus non-freezing movement in this Parkinson’s disease cohort.

![Figure 1. Recorded signals](figures/problem_signal.png)

Figure 1. Raw vertical acceleration from the three sensors, in g, around the first annotated freeze in S01R01. Time zero is the original annotation onset; orange shading marks every freeze-labelled interval in the view. The fixed first-event example is selected by recording and time, independently of detector performance. Signals retain gravity and have not been filtered. Source: original dataset text file; 1 g = 1,000 mg.

### 1.2 Cohort composition

![Figure 2. Participant composition](figures/participant_composition.png)

Figure 2. Annotated non-freezing and freezing minutes by participant, before quality exclusions; label 0 is excluded. Source: recording_audit.csv. S04 and S10 have no annotated freezes.

The recordings contain 297.09 annotated minutes, including 28.85 freezing minutes (9.7%) and 237 freeze episodes. Always assigning the non-freezing label would be correct for 90.3% of annotated sample time while detecting no freezes, which motivates balanced accuracy and separate sensitivity measures. S04 and S10 have no annotated freezes; their recordings remain useful for assessing false alarms. Unequal participant exposure and short episodes motivate participant-separated evaluation and explicit timing analysis.
<!-- MIDPOINT_END -->

## 2. Materials and methods

### 2.1 Data and source review

All supplied substantive files are listed with byte counts and SHA-256 hashes in `tables/source_inventory.csv`. Both PDFs, the README, HTML documentation, five MATLAB files, one MATLAB plotting backup and three images were reviewed. All 17 recordings were parsed in full. The public release describes three triaxial sensors at 64 Hz and labels 0 (outside experiment), 1 (non-freezing) and 2 (freezing) [1,2]. All runs of a participant are evaluated together. S04 and S10 have no observed freezing. Per-recording and per-channel audits are provided. The local labels contain 237 contiguous freeze episodes. No labels were edited.

### 2.2 Causal processing

Outside-experiment rows are excluded. Within experiment time, any all-zero triaxial sensor vector or any axis magnitude above 8,000 mg marks the sample unavailable. This fixed amplitude gate is an analysis heuristic, not a verified sensor limit; 16,000 mg is evaluated by full nested refitting as a sensitivity check. A common all-three-sensor mask is used for every configuration to avoid confounding sensor count with data availability. The policy was introduced after the earlier analysis and is not a preregistered decision. Original events remain unchanged. Rejected intervals, experiment boundaries or timestamp gaps over 32 ms split the data; no interpolation or concatenation crosses these gaps. Learned models use acceleration in g and a fourth-order causal Butterworth low-pass filter at 20 Hz with first-sample initialization. After one second of settling, complete trailing windows produce decisions every 0.5 seconds. Filter and controller states reset at quality-segment boundaries; no window crosses a rejected interval or recording boundary. The current label is the last sample’s annotation; mixed windows are retained.

Each axis contributes RMS, population variance, log locomotor power (0.5 ≤ f < 3 Hz), log freeze power (3 ≤ f ≤ 8 Hz), and log power ratio. Power uses a mean-removed rectangular periodogram and disjoint bin sums, with a 1e-10 floor. Each sensor contributes 15 features. Sensor count is a nested subset, not all possible placements.

<!-- RESEARCH_METHODS_START -->
### 2.3 Decoder selection and rationale

**Linear discriminant analysis (LDA)** learns a linear separation using class means and a shared covariance estimate. Shrinkage stabilizes that estimate when features are correlated. It is a compact, fast reference for a small participant cohort.

**Logistic regression (LR)** directly models the freezing probability with a linear score. L2 regularization controls coefficient size, and balanced class weights address the unequal numbers of freezing and non-freezing windows. It offers a second inexpensive linear decoder with different statistical assumptions. Both use training-only standardization and nested participant-separated tuning. Their scores are not established as calibrated clinical probabilities.

**Historical freeze-index (FI) detector:** a fixed ankle-vertical spectral power-ratio threshold provides a transparent reference to the supplied detector core. It does not learn from this cohort; differences in preprocessing and scoring prevent claiming reproduction of the publication’s headline results.

LDA and LR are each tested with time-only, frequency-only and combined features at 4 s with all three sensors. The cue-aware extension keeps spectral LDA and changes training-only selection of its threshold, persistence and cooldown; it is not a third learned decoder.
<!-- RESEARCH_METHODS_END -->

### 2.4 Estimation and validation

For each configuration, outer LOSO holds out one participant. Three-fold GroupKFold on the nine outer-training participants selects LDA shrinkage (auto or 0.1), or logistic-regression C (0.01, 0.1 or 1), and thresholds 0.10–0.90 by 0.05. The inner objective is mean participant balanced accuracy; for a single-class participant it is recall of the available class. Each StandardScaler is fitted inside its training pipeline [3,4]. Logistic regression uses balanced class weights, L2 regularization and 2,000 maximum iterations. Seed is 2026. The chosen pipeline is refitted on the outer-training set, then predicts the outer-test participant. The 4-second, three-sensor comparison is primary; the remaining ablations are exploratory.

### 2.5 Historical detector

The fixed detector uses raw ankle vertical acceleration, a 256-point FFT, 0.5-second hop, FI > 3 and total band energy ≥ 2¹² in the supplied MATLAB convention. Its one-based frequency-bin indexing, shared boundary bin, trapezoidal integration scale and initial sample offset are preserved. The subject-indexed thresholds in the supplied demonstration script are not used. This analysis resets at valid-block boundaries and scores endpoints without the original transition-tolerance rule, so published sensitivity/specificity values are not directly comparable. Ankle-only learned models provide sensor-matched references; the detector is not a modern optimized baseline.

### 2.6 Controller and outcomes

Two consecutive positive predictions permit a cue if at least 2 seconds have elapsed since the prior cue. Cues repeat under sustained positive predictions. Controller state resets at block boundaries. A false cue occurs at a non-freezing timestamp. An event is detected only if a cue lies inside its annotated half-open interval. Latency measures onset to first in-event cue, conditional on detection. Missed and unobservable events remain in sensitivity denominators. No onset/offset grace period is used. Primary false-cue rates use decision-available exposure: each endpoint contributes up to the next 0.5-second update, truncated at its quality-segment boundary. Dropouts, filter settling and window startup therefore contribute no available exposure. Full-annotated-time rates are retained separately. Decision coverage and original all-event sensitivity prevent abstention from being mistaken for successful recognition. Quality segments map back to original event blocks; events spanning a rejected interval are never fragmented or dropped.

Participant-macro outcomes give each eligible participant equal weight. Absent-class sensitivity, precision with no positive predictions, and event sensitivity without events are undefined and omitted only from their respective macro means. Single-class balanced accuracy is available-class recall. Pooled event sensitivity and false-cue rate are also supplied. Percentile intervals use 2,000 whole-participant bootstrap resamples conditional on fitted predictions; paired differences resample the same subjects. These intervals do not refit models or constitute multiplicity-controlled hypothesis tests.

### 2.7 Computational measurements

Host feature timing includes filtering all channels, feature extraction and Python record construction. Single-decision and batch prediction timing are reported separately. Float64 input buffer bytes and serialized model sizes are estimates of component storage; they do not measure peak RAM, energy or embedded execution. Full runtime and installed package versions are retained.

## 3. Results

<!-- RESEARCH_RESULTS_START -->
### 3.1 Feature representation and decoder comparison

The heatmap summarizes held-out participants, not training accuracy. Each column uses the same 4-s window, three sensors and 0.5-s hop. Panel A shows balanced accuracy, defined as (sensitivity + specificity)/2, for the eight participants with both classes. Panel B shows specificity separately for S04 and S10, who have no annotated freezes. Their freezing sensitivity and ROC-AUC are undefined. Each panel’s title and colorbar name the same metric.

**LDA:** time-only 68.9% balanced accuracy (95% participant-bootstrap interval 59.5%–78.9%); frequency-only 83.7% balanced accuracy (95% participant-bootstrap interval 78.4%–89.5%); combined 83.1% balanced accuracy (95% participant-bootstrap interval 78.4%–87.8%).

**LR:** time-only 67.6% balanced accuracy (95% participant-bootstrap interval 57.8%–77.2%); frequency-only 80.5% balanced accuracy (95% participant-bootstrap interval 75.3%–86.3%); combined 82.0% balanced accuracy (95% participant-bootstrap interval 77.6%–86.7%).

Frequency features give higher observed mean scores than amplitude/variance alone. Combining the domains gives little additional benefit in this comparison. The overlapping intervals and exploratory comparisons do not establish a superior decoder. All participant rows contribute equally to the mean; freezing sensitivity is undefined for the two negative-only participants.

The fixed FI reference reached 76.9% participant-macro balanced accuracy, 62.0% macro event sensitivity and 1.33 macro false cues per available minute. Its single-sensor input and different preprocessing limit direct interpretation against three-sensor learned models.

For spectral LDA, cue-aware tuning changed macro false cues from 4.14 to 1.69 per available minute, while macro event sensitivity changed from 79.2% to 65.1%. These are two operating points of LDA, not separate decoder families.

![Figure 3. Participant-level decoder comparison](figures/decoder_heatmap.png)

Figure 3. Panel A: held-out balanced accuracy, (sensitivity + specificity)/2, for eight participants with both classes. Panel B: specificity for S04 and S10, who have no recorded freezes; their sensitivity and ROC-AUC are undefined. Each panel uses its own correctly named colorbar. All columns use 4-s windows, three sensors and matched decision grids. Source: feature_approach_subject_metrics.csv.

### 3.2 Primary combined-feature comparison

<!-- RESEARCH_RESULTS_END -->

Across 17 recordings from 10 participants, the local files contain 1,917,887 samples, 297.09 annotated minutes and 237 contiguous freeze episodes. Freeze exposure is 28.85 minutes (9.7% of annotated time).

For the primary 4-second, three-sensor LDA model, participant-macro balanced accuracy was 0.831 (95% participant bootstrap interval 0.786–0.880), sensitivity 0.778, and precision 0.414. Macro cue-event sensitivity was 0.784; pooled event sensitivity was 0.793. The controller produced 3.797 false cues per decision-available minute (pooled). The mean of participant median latencies among detected events was 1.40 seconds.

For the primary 4-second, three-sensor LR model, participant-macro balanced accuracy was 0.820 (95% participant bootstrap interval 0.776–0.867), sensitivity 0.785, and precision 0.389. Macro cue-event sensitivity was 0.782; pooled event sensitivity was 0.823. The controller produced 4.511 false cues per decision-available minute (pooled). The mean of participant median latencies among detected events was 1.56 seconds.

The paired participant-macro balanced-accuracy difference (LR minus LDA) was -0.011, with a 95% bootstrap interval of -0.045–0.017. This exploratory interval is conditional on the fitted folds; no multiplicity-adjusted superiority claim is made.

A cue here means a simulated timestamp, not measured therapeutic benefit. All latency summaries condition on detection and should be interpreted alongside missed events. The exploratory ablations do not provide an unbiased performance estimate for a configuration chosen after inspecting the results.

The audit identified an entirely zero-valued thigh sensor throughout S03R03’s annotated portion. S10R01 also contains partial thigh/trunk dropouts. The corrected primary analysis rejects all-zero sensor vectors and values exceeding 8 g before filtering, splits at every rejected interval, and refits all models. A threshold-sensitivity analysis repeats the primary models at 16 g. LDA then had macro balanced accuracy 0.833 and macro cue-event sensitivity 0.777 at 16 g. LR then had macro balanced accuracy 0.831 and macro cue-event sensitivity 0.786 at 16 g. This is a quality-control sensitivity analysis, not external validation or a rule for repairing sensor dropout.

The common sample quality gate retains 285.21 of 297.09 annotated minutes; settling and full-window requirements reduce decision coverage further. All 237 original events remain in the scoring denominator. See DATA_QUALITY.md for interval-level exclusions and coverage.

Table 1 reports participant-macro point estimates and 95% participant bootstrap intervals at 4 seconds. Latency is the mean of participant medians among detected events. This differs from a pooled event median.

| Decoder | Sensors | Balanced accuracy | Sensitivity | Precision | Event sensitivity | False cues / available min | Conditional latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LDA | 1 | 0.806 [0.766, 0.847] | 0.761 [0.644, 0.876] | 0.373 [0.208, 0.524] | 0.771 [0.670, 0.865] | 4.655 [2.552, 7.328] | 1.643 [1.154, 2.288] |
| LR | 1 | 0.824 [0.783, 0.863] | 0.801 [0.710, 0.885] | 0.345 [0.206, 0.488] | 0.828 [0.758, 0.901] | 4.588 [2.905, 6.544] | 1.382 [1.073, 1.858] |
| LDA | 3 | 0.831 [0.786, 0.880] | 0.778 [0.687, 0.876] | 0.414 [0.236, 0.580] | 0.784 [0.698, 0.872] | 3.991 [1.495, 7.077] | 1.404 [1.020, 1.876] |
| LR | 3 | 0.820 [0.776, 0.867] | 0.785 [0.682, 0.889] | 0.389 [0.208, 0.561] | 0.782 [0.708, 0.846] | 4.533 [2.234, 7.319] | 1.560 [1.160, 1.970] |
| FI-fixed | 1 | 0.769 [0.691, 0.856] | 0.487 [0.348, 0.637] | 0.459 [0.298, 0.607] | 0.620 [0.511, 0.735] | 1.334 [0.675, 2.261] | 2.096 [1.594, 2.779] |

Additional window/sensor ablations, replay, participant outcomes and event distributions are retained in analysis/figures. Full per-subject counts, selected fold parameters and compute costs accompany the manuscript.

<!-- RESEARCH_FEEDBACK_START -->
### 3.3 ROC-AUC and complementary classification metrics

ROC-AUC measures score ranking across decision thresholds; balanced accuracy evaluates a selected operating threshold. For the primary combined-feature, 4-s, three-sensor classifiers, participant-macro ROC-AUC is **0.901 [0.851, 0.935] for LDA** and **0.897 [0.844, 0.934] for LR** (95% participant-bootstrap intervals). AUC is computed from continuous held-out scores separately for each eligible participant, then averaged over eight participants. S04 and S10 are excluded from AUC because they contain only non-freezing observations; they remain in specificity, false-cue and coverage reporting.

The ROC plot averages interpolated participant curves with equal participant weights. Its legend reports the mean of the original participant AUCs, rather than the area under the interpolated mean curve. No outer-test labels select model settings. Intervals condition on fitted models and do not account for model-refitting uncertainty.

Average precision summarizes precision–recall behavior and is useful alongside ROC-AUC because freezing is rare; it is not a trapezoidal PR-AUC. F1 combines precision and sensitivity at the selected threshold. These window-level metrics do not replace event sensitivity, latency, false-cue burden or availability. The six-setting table uses feature-comparison bootstrap intervals; the primary ROC legend uses the primary study intervals. Combined-feature point estimates agree; interval endpoints can differ slightly because the saved bootstrap draws differ.

![Primary classifier ROC curves](figures/classifier_roc.png)

Figure 4. Participant-mean ROC curves for primary combined-feature LDA and LR (4 s, three sensors). Eight participants with both classes receive equal weight. Legends show macro AUC and conditional 95% participant-bootstrap intervals. Source: out_of_subject_predictions.parquet and summary.csv.

| Decoder / features | ROC-AUC [95% interval] | Average precision | F1 | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| LDA-time | 0.809 [0.725, 0.877] | 0.400 | 0.235 | 0.335 | 0.933 |
| LR-time | 0.815 [0.724, 0.881] | 0.417 | 0.227 | 0.516 | 0.806 |
| LDA-frequency | 0.892 [0.839, 0.931] | 0.604 | 0.440 | 0.795 | 0.840 |
| LR-frequency | 0.887 [0.838, 0.926] | 0.582 | 0.398 | 0.786 | 0.795 |
| LDA-combined | 0.901 [0.849, 0.937] | 0.627 | 0.458 | 0.778 | 0.848 |
| LR-combined | 0.897 [0.843, 0.934] | 0.598 | 0.433 | 0.785 | 0.830 |

### 3.4 Sensor contribution and redundancy

The dataset contains **three triaxial accelerometers**, attached to the **ankle, thigh and trunk**: nine acceleration channels, not nine separate sensors. The existing combined-feature study evaluates ankle alone, ankle + thigh, and all three at 2-, 4- and 6-s windows. The comparison below holds the window at 4 s and uses nested participant-separated fitting for each subset.

For LDA, mean ROC-AUC is **0.887 → 0.902 → 0.901** as sensors are added; LR gives **0.887 → 0.904 → 0.897**. Reported macro balanced accuracies are LDA **80.6% → 83.2% → 83.1%** and LR **82.4% → 84.0% → 82.0%**. Those balanced-accuracy summaries retain the existing available-class convention: S04 and S10 contribute specificity alone. ROC-AUC and event sensitivity exclude those two participants because the required positive class/events are absent.

Ankle-only models already discriminate freezing; adding the thigh raises the observed mean discrimination. The trunk provides no clear additional gain in these nested comparisons. This is evidence of diminishing incremental value, **not proof that any sensor is redundant or unnecessary**. Intervals reflect substantial participant uncertainty. Thigh alone, trunk alone, and ankle + trunk have not been evaluated, so this study does not identify a unique minimal sensor set. All subsets share the three-sensor quality mask, which prevents attributing availability gains to sensor removal. A subsequent study should evaluate all seven nonempty subsets, select the subset inside training folds, and validate the locked choice independently.

![Sensor-subset comparison](figures/sensor_subsets.png)

Figure 5. Nested sensor-subset comparison at 4 s with combined features. Points are participant-macro outcomes; bars are 95% conditional participant-bootstrap intervals. All three means ankle + thigh + trunk. ROC-AUC and event sensitivity use eight eligible participants. All subsets share the three-sensor quality mask. Source: summary.csv.
<!-- RESEARCH_FEEDBACK_END -->

## 4. Discussion

Classification and cueing are different outcomes: persistence and refractory timing can suppress short freezes while limiting repeated triggers. High detected-event latency performance can conceal missed episodes, so sensitivity must accompany latency. Participant-level outcomes expose variability obscured by pooling large numbers of overlapping windows. Inclusion of the two non-freezing participants permits an assessment of nuisance cueing, but not their event sensitivity.

The sample comprises ten participants recorded under a laboratory protocol. Training cohorts overlap across LOSO folds, the confidence intervals condition on the fitted models, and the many exploratory configurations create selection risk. There is no independent replication cohort. Neither observed cue timing nor offline detection establishes therapeutic efficacy; cueing does not change the prerecorded trajectory. Clinical response, end-to-end hardware latency and acceptability remain unmeasured.

The source acquisition study included sessions with and without auditory assistance. The sample-level release used here does not identify those intervention conditions; the present model comparison therefore does not stratify by them or infer an untreated natural history. This is another reason replayed cue timestamps cannot estimate a treatment effect.

Additional limitations are uncertain annotation boundaries, strict endpoint labeling, differing startup grids and preprocessing for the historical baseline, a limited hyperparameter search, fixed cue logic, no external probability calibration, and no validated repair or fallback decoder for missing sensors. Sensor count changes information as well as dimensionality; all possible placements were not compared. All-zero sensor vectors are rejected; individual zero-valued axes are retained. Amplitude gating is a heuristic, and reduced decision coverage is reported. Demographic subgroup inference is not supported by the supplied sample-level files. Host benchmarks cannot establish wearable resource requirements.

Future work should lock a model and operating point before external daily-living validation, specify acceptable false-cue burden, evaluate sensor failure, and study assistance prospectively under an appropriate approved protocol.

<!-- RESEARCH_DISCUSSION_START -->
### 4.1 Generalization across participants and sensor reapplication

**Original proposal feedback.** Evaluate whether the algorithm generalizes across people and across sensor removal/reapplication, including exact placement and the gravitational vector.

**Across participants.** Each outer test fold holds out one complete participant, with all their recordings excluded from scaling, fitting and inner tuning. This evaluates transfer to unseen participants within this ten-person laboratory cohort. It does not establish transfer to an independent cohort, daily living or different acquisition protocols.

**Across sensor applications.** Frozen-model stress tests evaluate a defined 30° coordinate rotation, +10% gain and a trunk outage. The implemented rotation mixes x/z and leaves the designated vertical y axis unchanged. For gravity aligned with y, the vector is unchanged; arbitrary pitch/roll changes in gravitational projection are not tested. Physical displacement can also change the measured movement and attachment artifacts, which a coordinate rotation does not reproduce. Simulated outage tests missing input, not removal followed by reattachment. For the cue-aware system, macro event sensitivity is 65.1% on original inputs, 64.0% under the defined rotation and 52.0% under trunk outage; outage reduces pooled decision coverage from 93.8% to 76.8%. These results support only the specified perturbations.

**Required validation.** Collect repeated sessions after independently removing and reattaching each sensor, recording attachment location and orientation. Test frozen models on held-out participants and held-out reattachment sessions. Extend simulation to independent three-dimensional rotations, including pitch and roll, while separating rotation from physical placement changes. Compare orientation-resistant vector-magnitude features and training-only gravity alignment/rotation augmentation under the same nested protocol; these are proposed methods, not demonstrated improvements. Report participant/session ROC-AUC, event sensitivity, false cues, latency and availability. Any session calibration must use a predefined procedure without test outcome labels.

### 4.2 Methodological challenges and limitations

- **Participant differences and limited data:** ten laboratory participants vary in exposure and movement patterns; strong scores on one participant do not establish daily-living generalization.
- **Class imbalance:** freezing is only 9.7% of annotated time. Always predicting non-freezing would look accurate while missing every freeze; balanced accuracy, sensitivity and cue burden must be read together.
- **Sensor reliability:** zero-vector dropouts and amplitude artifacts remove usable intervals. Quality gates, settling and complete-window requirements reduce availability; missing decisions cannot be counted as correct negatives.
- **Timing and short episodes:** causal filtering, trailing windows and persistence delay cues; some episodes end before detection. Annotation-boundary uncertainty also affects strict onset scoring.
- **Nuisance cues versus missed freezes:** classification-tuned thresholds can trigger frequent false cues. Cue-aware tuning reduces burden at a cost in event sensitivity; detection latency is conditional on events actually detected.
- **Scope of evidence:** retrospective simulated cues do not measure assistance benefit, calibrated probabilities or performance on wearable hardware.

### 4.3 Future work

1. Freeze the feature set, decoder and cue policy, then test on an independent cohort in daily living; report participant variation, decision coverage and all original events.
2. Define acceptable false-cue burden and delay with intended users, and evaluate calibration and operating points using training/validation data.
3. Extend rotation, gain and outage tests; validate sensor-specific quality masks and any proposed missing-sensor fallback before deploying a reduced-sensor device.
4. Study short-event misses and annotation uncertainty, and benchmark streaming latency, memory, energy and inference on the intended wearable.
5. After technical validation, conduct an appropriately approved prospective study to test whether delivered cues improve walking and usability.
<!-- RESEARCH_DISCUSSION_END -->

## 5. Conclusion

This release provides a complete audit, nested participant-separated classifier comparison, and causal cue simulation for the supplied project proposal. Its outputs quantify recognition, missed episodes, false-cue burden and timing while separating those results from unmeasured clinical effects.

## Data, code and reproducibility

Original user files remain intact. `Daphnet_FoG_Research.ipynb` executes the full analysis; `fog_analysis.py` implements it, `verify_analysis.py` checks important behaviors, and `fog_report.py` generates this draft. CSV and Parquet files retain fold, prediction, event and cue audit trails. `requirements-lock.txt` and `environment.json` document dependencies. All results are generated from the local release; no external patient data were added.

## Data provenance

This analysis uses the supplied de-identified public release. The original documentation reports local ethics approval for the acquisition study [1]. No new participant recruitment or intervention occurred in this computational project. 

## References

[1] Bächlin M, Plotnik M, Roggen D, Maidan I, Hausdorff JM, Giladi N, Tröster G. Wearable Assistant for Parkinson’s Disease Patients With the Freezing of Gait Symptom. IEEE Transactions on Information Technology in Biomedicine. 2010;14(2):436–446. Supplied preprint in `doc/`.

[2] Daphnet Freezing of Gait. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait. DOI: https://doi.org/10.24432/C56K78.

[3] scikit-learn. Common pitfalls and recommended practices. https://scikit-learn.org/stable/common_pitfalls.html.

[4] scikit-learn. GroupKFold. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html.

[5] Final Project Proposal. Supplied project document.

<!-- SIGNAL_METHODS_START -->
## Appendix B. Signal-method verification and spectral sensitivity

### Sampling and causal timing checks

The inverse median interval is 62.5 Hz because integer-millisecond timestamps alternate between 15 and 16 ms. Whole-record elapsed-time estimates remain about 64 Hz, with maximum deviation from the nominal 64-Hz clock only **0.625 ms**. We therefore retain the documented 64-Hz sampling rate and do not resample these already uniform, quantized recordings to 62.5 Hz.

Stateful filtering in chunks of 1, 17, 64 or 127 samples exactly reproduces batch causal filtering in the tested sequence. A future perturbation that introduces invalid samples after sample 1200 leaves all verified pre-sample-1000 features unchanged, including a preceding quality gap. Results are in `signal_validation.json`; sample-clock and filter group-delay tables are supplied. Frequency-specific filter delay is not the entire detector latency. A 4-s model needs about **4.984 s** after a segment begins before its first decision; during steady operation, decisions update every 0.5 s.

### Exact spectral redundancy and exploratory ablations

For each axis, the implemented log freeze index equals log freeze power minus log locomotor power, with identical numerical floors. The 27 spectral features therefore have only 18 independent linear dimensions; the training-only diagnostic (S01 excluded) confirms rank **18**. Removing log freeze power leaves log locomotor power and log FI, from which the dropped feature can be reconstructed. No new predictive information is introduced. Changing coordinates can change regularization, so identical information does not guarantee identical learned scores.

A second sensitivity replaces the 4-s rectangular periodogram with Welch estimates: three overlapping 2-s periodic-Hann subsegments at 50% overlap inside each complete 4-s trailing window. The bands, sensor count, outer decision grid and decoders remain fixed. Bin spacing changes from 0.25 to 0.5 Hz; this is a comparison of estimator configurations, not an isolated proof that tapering alone caused any change. The historical published detector is untouched.

LDA macro balanced accuracy is **0.837** for the original rectangular features, **0.832** for the 18-feature representation and **0.829** for Welch. LR results, cue burden, paired conditional participant intervals and model sizes are also saved. There is no unambiguous overall gain, and the existing primary and cue-aware models are retained. These comparisons were added after the earlier results and are explicitly exploratory; selecting the highest outer score would require new validation.

### Diagnostic figures and limits

- `spectral_diagnostics`: PSD contrast and correlation use training participants only, excluding S01; PSD classes use the shared participants with pure windows in both classes. Shading describes across-participant variability.
- `causal_spectrograms`: a fixed S01 example illustrates 2-s versus 6-s trailing windows. Every spectrum is timestamped at its final available sample. Shared color limits are a visualization choice, not a trained normalization.
- `onset_aligned_features`: all 237 events are aligned for descriptive analysis, averaged within each of eight participants before averaging across people. Only available past decision values are carried up to the next update/segment boundary. Gaps remain unavailable. Positive offsets can occur after an event ends, and nearby freezes can contaminate a pre-onset baseline. This plot cannot establish prediction of future freezing and never supplies model inputs.
- `spectral_methods`: nested participant-separated comparisons and the fixed two-vote/two-second cue controller. All original events remain in scoring.

The clinical/dataset limitations are unchanged: ten laboratory participants, no independent external cohort or measured effect of cueing. The analyses evaluate the same current-state detection and simulated cueing system.

### References

Bächlin et al., IEEE TITB 14(2):436–446 (2010); Daphnet DOI 10.24432/C56K78. Implementation references: [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) and [causal SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html).

<!-- SIGNAL_METHODS_END -->

<!-- ENGINEERING_START -->
## Appendix A. Cue-aware controller selection and sensor stress tests

### Question and study status

Can a training-selected controller reduce nuisance cueing, and what sensitivity, delay and availability are sacrificed? This is an **exploratory extension** conducted after the original feature comparisons. The fixed architecture is frequency-domain LDA, four-second windows and all three sensors. The data still comprise ten laboratory participants; these experiments do not add participants or external validation.

### Training-only operating-point selection

Each outer fold reserves one participant. On the other nine, three grouped inner folds generate out-of-participant scores for LDA shrinkage `auto` and `0.1`. The inner grid jointly selects shrinkage, threshold (0.2–0.9 by 0.1, plus an explicitly silent 1.01 candidate), persistence (1/2/3 decisions) and cooldown (2/4/8 seconds). It maximizes participant-macro event sensitivity subject to mean false cues per available minute ≤ 2, breaking ties toward lower burden. The target is an illustrative engineering choice, not a clinically agreed requirement. All original training-participant events remain in the inner denominator. The selected pipeline is refitted on the nine training participants and tested once on the held-out participant. Fold membership, inner split membership, every candidate and the selected parameters are saved.

The reference is the independently reproduced frequency-domain LDA whose threshold optimizes inner balanced accuracy, followed by the original two-vote/two-second controller. Its original held-out scores were reproduced to numerical tolerance before comparison.

### Held-out trade-off

- Primary participant-macro false-cue burden: **4.14 → 1.69 per available minute** (59.2% reduction).
- Secondary pooled false-cue burden: **3.84 → 1.69 per available minute** (55.9% reduction).
- Participant-macro all-event sensitivity: **79.2% → 65.1%**.
- Mean participant median latency among detected episodes: **1.36 → 2.13 seconds**.
- Pooled decision coverage: **93.8%**, unchanged between the two original-input systems.
- Macro held-out false-cue rate: **1.69/min**. Individual participant rates reach **7.89/min**, so the mean inner constraint is not a guarantee for every new patient.

This is a measured trade-off, not an across-the-board improvement. Lower nuisance burden costs missed events and longer conditional latency. Even the quieter pooled setting corresponds to about **101 false cues per available hour**; reduction alone does not establish practical acceptability. The cue-aware system detects 22.9% of the 48 events shorter than two seconds. Paired intervals resample the same participants, condition on fitted folds and are exploratory; they do not establish clinical utility or include model-refitting uncertainty.

### Frozen-model sensor stress tests

Outer-test inputs alone are perturbed: (1) all triaxial sensors rotated 30° about the vertical axis, (2) all axes multiplied by 1.10, or (3) trunk axes forced to zero over the last 20% of annotated samples in each recording. Quality gating, segmentation, causal filtering, warmup and feature extraction are rerun on the altered raw inputs. Models, scaling, thresholds and controller parameters remain frozen. The original events are never removed. The implemented rotation mixes x/z and leaves the designated vertical y axis unchanged. A gravity vector aligned with y is therefore unchanged; arbitrary pitch/roll and gravitational projections are not tested. Rotation is a coordinate transform, not a full biomechanical model of sensor displacement. Trunk outage tests missing input, not removal and reattachment. Repeated physical remounting sessions and held-out session evaluation remain necessary. The fault schedules are illustrative simulations, not estimates of real fault prevalence.

Under the defined trunk outage, cue-aware macro all-event sensitivity becomes **52.0%** and decision coverage becomes **76.8%**. This exposes why accuracy measured only on retained windows can hide a system's unavailability. Abstention prevents classification of missing values but does not recover missed events or constitute validated fault repair.

### Engineering decision

Retain both frozen operating points for the research prototype: the classification-tuned reference prioritizes event detection; the cue-aware candidate provides a quantified lower-burden option for laboratory replay. A user-informed acceptable miss/false-cue/latency trade-off must be agreed before choosing a clinical operating point. A standalone low-sensor device also needs a separate availability study because these comparisons use a common three-sensor quality mask. Next steps are independent daily-living validation, target-device measurements and approved prospective evaluation of whether cueing helps walking.

### Reproducibility

`engineering_analysis.py` produces fold/grid audits, held-out stress predictions and outcome tables. `engineering_report.py` creates four figure sets and this interpretation. Tables: `engineering_summary.csv`, `engineering_subject_metrics.csv`, `engineering_fold_parameters.csv`, `engineering_inner_grid.csv`, `engineering_events.csv`, `engineering_paired.csv` and `engineering_event_duration.csv`. Model selection and simulated faults are disclosed, rather than inferred from favorable test results.

<!-- ENGINEERING_END -->
