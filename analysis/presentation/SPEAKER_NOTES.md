# Scientific presentation: speaker notes

Ten slides with a planned ten-minute speaking/demo budget. Rehearse and adjust to speaking rate. The deck contains scientific content, without grading or submission instructions.

## 1. Freezing of gait in Parkinson’s disease (35 s)

Introduce the intended user: a person with Parkinson’s disease who experiences freezing of gait. Our system replays wearable accelerometer data, recognizes a state and triggers simulated assistance. The engineering question is not just whether a classifier is accurate, but whether its output can drive a useful cue controller. We measure recognition, nuisance cues, delay and unavailable time. Explain at the start that this is a retrospective laboratory-data study; it does not measure whether auditory assistance improves walking.

## 2. Ten participants, 237 annotated episodes (55 s)

Describe ankle, thigh and trunk acceleration. Label zero means outside the experiment and is excluded; non-freezing includes standing, walking and turning. Two participants have no observed freezing and still contribute specificity and nuisance-cue measurements. Exposure and episode counts vary greatly across people. Stress that ten participants is a proof-of-concept limitation even though there are nearly two million samples. We report participant-level outcomes and keep every run from a participant together. Additional simulated conditions do not increase the sample size.

## 3. Quality checks precede signal filtering (60 s)

Show the abrupt large-value burst and the long sensor dropout. Filtering cannot reconstruct missing readings, and an impulse can contaminate later filtered samples. We therefore gate raw samples before filtering, never interpolate long gaps, and reset filter/controller state at each new valid segment. The eight-g rule is an analysis heuristic, not a verified hardware range; a sixteen-g sensitivity refit is supplied. One second of settling and a full trailing window are required after every reset. All original freeze events remain in the evaluation denominator so unavailability is not rewarded.

## 4. Classifier discrimination across thresholds (70 s)

ROC-AUC measures ranking across thresholds; balanced accuracy evaluates a selected threshold. Curves average participants equally; the AUCs are computed on continuous held-out scores and then averaged. S04 and S10 have no freezes, so their AUC and freezing sensitivity are undefined; they remain in specificity and false-cue outcomes. Explain the original primary comparison: combined features, four-second windows and all three sensors. LDA uses covariance shrinkage and LR uses L2 regularization with balanced class weights. They are compact linear decoders; the comparisons do not establish a clear winner. Average precision and F1 are in the report, because ROC-AUC alone does not characterize precision under class imbalance. Cue burden and missed events remain separate system outcomes.

## 5. Hold out the participant during all tuning (75 s)

Walk through the pictured S01 example. All S01 runs are held out. On the other nine participants, each inner split fits the scaler/model on its training people and predicts the validation people. Those inner predictions choose settings. The final fold model is refitted on all nine training participants and applied to S01 once. Repeat for all ten outer participants. This prevents overlapping windows from the same person entering both sides of a split. Bootstrap intervals resample people, condition on these fitted folds, and do not capture all training uncertainty. The architecture itself was chosen after earlier exploratory results.

## 6. A decoder score becomes an assistance cue (80 s)

Explain probability/score, threshold, persistence and cooldown. The reference uses a threshold selected for inner balanced accuracy, two positive decisions and a two-second cooldown. The second panel shows a frozen cue-aware policy selected on the other nine participants. This first-event S01 example is fixed independently of model success; it is not a substitute for cohort results. Use the saved replay figure to explain the frozen systems, then show the sensor-outage results on the following slides. The notebook uses static figures without interactive controls.

## 7. Lower cue burden has a measurable cost (70 s)

State the objective explicitly: maximize inner mean event sensitivity subject to an illustrative mean nuisance-cue budget of two per available minute. Threshold, persistence, cooldown and shrinkage are selected together using inner data only. The held-out result is a reduction in false-cue burden with lower event sensitivity and longer conditional latency. The duration plot exposes where the loss occurs, particularly short episodes. Explain that conditional latency excludes misses, so sensitivity must always accompany it. The target is an engineering illustration without clinical endorsement. Neither setting is universally better; a clinical operating point requires intended-user requirements.

## 8. Sensor faults can hide behind retained-window accuracy (65 s)

The perturbations affect only outer-test raw inputs; trained models, scaling, thresholds and cue policies remain frozen. Quality gates and the signal pipeline are rerun, so dropout correctly creates unavailable time rather than fabricated measurements. Classification accuracy on retained windows can remain fairly stable while the system misses more original events. Our coverage and all-event sensitivity reveal that failure. The rotation mixes x/z and leaves the designated vertical y axis unchanged. Gravity aligned with y is unchanged, so arbitrary pitch/roll and changed gravity projection are not evaluated. Rotation is a coordinate transformation, not a physical displacement simulation; outage is not reattachment. Repeated remounting sessions and held-out-session testing remain future work. Fault schedules are defined stress tests, not estimates of real-world failure rates. These data remain the same ten laboratory participants.

## 9. How many accelerometers are needed? (55 s)

The nested four-second combined-feature comparison tests ankle alone, ankle plus thigh, and all three sensors. LDA macro ROC-AUC is 0.887, 0.902 and 0.901; LR is 0.887, 0.904 and 0.897. The ankle alone already discriminates, the thigh increases observed mean AUC, and the trunk provides no clear incremental improvement. These are exploratory comparisons with participant uncertainty, not proof of necessity or redundancy. We have not tested thigh alone, trunk alone or ankle plus trunk. All subsets use a common three-sensor quality mask, so removing a sensor here does not demonstrate improved availability. Evaluate all seven nonempty subsets with training-only subset selection and independent validation before committing to a minimal device. Host timing and storage do not establish wearable deployment performance.

## 10. What the project establishes—and what comes next (35 s)

Close with the engineering evidence: complete sensor-to-feedback replay; separate feature and decoder comparisons; quality handling before filtering; nested, participant-separated model and controller selection; all-event, latency and availability scoring; and controlled sensor stresses. The project does not establish clinical benefit or broad generalization. Next steps are intended-user requirements, locking an operating point, independent daily-living validation, target-device benchmarks and prospective evaluation under appropriate approval. Point the audience to the executed notebook, full prediction/fold audit and reproducible package for details. Take questions about participant separation, latency conditioning, nuisance-cue budgets or missing-sensor handling.

## Questions to prepare for

- **Why only ten participants?** This public benchmark supports a proof of concept; windows do not replace participant diversity. Independent validation remains necessary.
- **Why nested participant separation?** It keeps identity and overlapping windows out of each held-out fold’s tuning.
- **What does the cue budget mean?** An illustrative inner mean constraint; it is neither clinically endorsed nor an individual-patient guarantee.
- **Did the system improve walking?** No treatment effect was measured; cues are simulated on unchanged recordings.
- **Why retain all events during outages?** Otherwise missing-sensor abstention could inflate apparent sensitivity.
- **Why is latency conditional?** Missed events have no detection time; report their frequency beside latency.
- **Do simulated faults establish real-world robustness?** They establish behavior under those defined transformations only.
- **What should be deployed?** Both settings remain research prototypes pending user-informed requirements and external/hardware validation.
- **Why retain 64 Hz when the inverse median timestamp interval gives 62.5 Hz?** Integer-millisecond quantization produces 15/16-ms intervals; whole-record timing agrees with 64 Hz within 0.625 ms. Resampling to the inverse median would introduce an error.

References: Bächlin et al. (2010), IEEE TITB 14(2):436–446; Daphnet dataset DOI 10.24432/C56K78. OpenAI Codex assisted code, figures and drafting.
