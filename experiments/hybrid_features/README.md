# Hybrid handcrafted + CNN experiment

[Follow-up: why hybrid LR helped S09 but hurt S05](DIAGNOSTICS.md).

[Follow-up: simulated cue comparison and runtime measurements](CUE_RUNTIME.md).

The hybrid LR model's participant-mean balanced accuracy was **3.12 percentage points higher** than handcrafted LR, after averaging each participant across seeds 2026, 2027 and 2028. It improved 4/8 participants with both classes. This is an exploratory comparison, not evidence of clinical benefit or a population-level superiority claim.

## Question and design

Do the 32 original-CNN features add useful information to the 45 handcrafted features? Concatenate the aligned feature vectors into 77 dimensions, standardize using training data, then fit a fresh LR or LDA decoder. CNN-only and hybrid use the exact same frozen encoder within each fold/seed. The primary comparison is hybrid LR versus handcrafted LR; LDA is secondary.

Reuses the original CNN notebook's 33,486 windows (3,455 freezing), four-second trailing windows, 0.5-second stride, endpoint labels, quality gates, causal 20 Hz filtering, and one-second settling period. Each of ten folds has seven training, two validation and one test participant. Training fits CNN normalization, CNN weights, feature scalers and decoders. Validation selects CNN checkpoint, decoder regularization and threshold. Test labels never select settings. The original supervised CNN uses Adam, no dropout, at most 30 epochs and patience five. This study does not rerun the regularized CNN.

LR uses C in [0.01, 0.1, 1.0]; LDA shrinkage is auto or 0.1; thresholds run from 0.10 to 0.90 in steps of 0.05. These grids and their tie breaking are unchanged from the notebook. All three systems have the same selection budget.

## Results

| Features | Decoder | BA % (8 people) | Sensitivity % (8) | Specificity % (10) | AUC × 100 (8) |
| --- | --- | --- | --- | --- | --- |
| CNN | LDA | 67.69 | 52.23 | 84.24 | 86.25 |
| CNN | LR | 75.87 | 70.36 | 83.91 | 87.75 |
| Handcrafted | LDA | 77.12 | 71.19 | 85.78 | 88.83 |
| Handcrafted | LR | 77.56 | 77.68 | 79.28 | 87.91 |
| Hybrid | LDA | 73.87 | 65.15 | 84.77 | 89.48 |
| Hybrid | LR | 80.68 | 77.73 | 85.05 | 90.77 |

Balanced accuracy, sensitivity and AUC average eight participants with both classes. Specificity averages all ten. Seeds are averaged within participant first; 24 participant-seed observations are not treated as 24 independent participants.

### Each seed

| seed | decoder | CNN | Handcrafted | Hybrid | Hybrid minus handcrafted (pp) |
| --- | --- | --- | --- | --- | --- |
| 2026 | LDA | 67.68 | 77.12 | 73.65 | -3.47 |
| 2026 | LR | 75.54 | 77.56 | 80.78 | 3.22 |
| 2027 | LDA | 69.44 | 77.12 | 74.60 | -2.52 |
| 2027 | LR | 76.44 | 77.56 | 81.68 | 4.13 |
| 2028 | LDA | 65.96 | 77.12 | 73.35 | -3.77 |
| 2028 | LR | 75.62 | 77.56 | 79.58 | 2.02 |

### Participant-level paired differences

| subject | decoder | hybrid_minus_handcrafted_pp | hybrid_minus_cnn_pp |
| --- | --- | --- | --- |
| S01 | LDA | -3.14 | 2.76 |
| S01 | LR | -4.49 | 3.86 |
| S02 | LDA | -10.82 | 1.29 |
| S02 | LR | 1.99 | 8.51 |
| S03 | LDA | -1.10 | 5.36 |
| S03 | LR | -0.14 | 2.93 |
| S05 | LDA | -7.83 | 3.85 |
| S05 | LR | -11.30 | 7.51 |
| S06 | LDA | 0.44 | 6.66 |
| S06 | LR | 10.13 | 5.71 |
| S07 | LDA | -4.86 | 3.66 |
| S07 | LR | 6.08 | 1.88 |
| S08 | LDA | -1.99 | 15.14 |
| S08 | LR | -2.55 | 4.43 |
| S09 | LDA | 3.28 | 10.66 |
| S09 | LR | 25.27 | 3.65 |

![Participant comparison](results/participant_comparison.png)

### Participants without freezing: specificity (%)

| subject | decoder | CNN | Handcrafted | Hybrid |
| --- | --- | --- | --- | --- |
| S04 | LDA | 99.29 | 98.03 | 99.86 |
| S04 | LR | 99.50 | 77.14 | 93.93 |
| S10 | LDA | 77.92 | 95.38 | 87.13 |
| S10 | LR | 88.59 | 96.18 | 87.51 |

## Interpretation and limits

Hybrid LR improved the mean in each of the three seeds, while hybrid LDA remained below handcrafted LDA. The largest seed-averaged LR gain was S09: **+25.27 percentage points**. The remaining seven eligible participants averaged **-0.04 points** relative to handcrafted LR. This descriptive, post-hoc breakdown shows that the overall gain is concentrated rather than broadly shared; it is not an alternative participant-selection rule. All eight remain in the primary result.

The result supports complementary predictive value for this particular LR pipeline on some participants, but does not establish general superiority. Performance alone cannot establish redundancy, overfitting, or a physiological mechanism. For participants without freezing, hybrid LR improved S04 specificity but worsened S10 specificity, so the tradeoff is also participant-dependent.

Only ten participants are available, and all three seeds reuse them and the same validation assignments. Overlapping windows are correlated. The existing CNN design was developed with earlier dataset results, so this remains exploratory. CPU/library differences can change learned weights and thresholds relative to the original Colab run; compare the contemporaneously rerun baselines, not unmatched historical scores. The project's main notebook uses a different nested protocol and its results are not interchangeable with this experiment. No cue-event, latency, or treatment-effect evaluation is performed here.

## Reproduce and inspect

From the repository root, install `experiments/hybrid_features/requirements-lock.txt` into a virtual environment, then run:

```sh
python experiments/hybrid_features/run.py --output /tmp/fog-hybrid-new-run
```

The runner refuses to overwrite an existing output directory. Default seeds are 2026, 2027, 2028. Published evidence includes protocol, code/data hashes, environment, all fold metrics, validation grids, training histories and the verification record. CNN weights, normalization arrays, fitted decoders and individual held-out window predictions were retained locally and excluded from the push following automatic approval review. A fresh run regenerates these files locally. Only load joblib artifacts you trust; metrics verification reads CSVs and does not unpickle them.

On the original complete local run, `python experiments/hybrid_features/summarize.py` recomputes metrics from saved predictions, checks validation selections and regenerates this report and plot. A fresh Git clone lacks the individual prediction files: to repeat that verification, move the bundled `results/` folder aside, run `python experiments/hybrid_features/run.py` with the default output, then run `summarize.py`. See `results/verification.json` for the checks performed before publication.
