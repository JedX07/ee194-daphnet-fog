# Why did hybrid LR help S09 but hurt S05?

The saved results point to **both participant-dependent score/threshold transfer and differences in discrimination**. The hybrid detects additional real freezing episodes for S09, but misses more episodes for S05. These diagnostics explain where the gain and loss occur; they do not establish a physiological mechanism or an exact causal decomposition.

All results below use the existing fitted LR models, original validation-selected thresholds, and seeds 2026, 2027, 2028. No model was refitted and no deployed threshold was changed. The two participants were chosen after seeing the original outcomes, so this is post-hoc analysis, not independent confirmation.

## 1. Window-level results

Values are means across three seeds. Sensitivity is the percentage of annotated freezing windows classified positive; specificity is the percentage of non-freezing windows classified negative.

| Participant | Features | Balanced accuracy | Sensitivity | Specificity | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| S09 | Handcrafted | 65.58% | 32.34% | 98.81% | 0.9618 |
| S09 | CNN | 87.20% | 77.63% | 96.77% | 0.9773 |
| S09 | Hybrid | **90.85%** | **85.81%** | 95.89% | **0.9805** |
| S05 | Handcrafted | **81.23%** | **75.21%** | 87.25% | **0.9096** |
| S05 | CNN | 62.42% | 29.78% | 95.07% | 0.8376 |
| S05 | Hybrid | 69.93% | 47.68% | 92.19% | 0.8693 |

S09's gain comes mainly from detecting freezing windows that handcrafted LR missed, at the cost of more false-positive windows. S05 shows the reverse tradeoff: fewer false positives but substantially more missed freezing windows. CNN-only already accounts for much of S09's gain over handcrafted; concatenation adds a smaller mean improvement and does not dominate CNN-only in every seed or at every operating point.

Evidence: [window metrics](results/diagnostics/window_metrics.csv).

## 2. Threshold transfer: why S09's handcrafted classifier missed freezing

For the S09 fold, the validation participants are S01 and S02. The handcrafted classifier's selected threshold is 0.80. At that threshold it detects 91.7% and 81.8% of their freezing windows, respectively, but only 32.3% of S09's.

Median handcrafted scores during freezing are 0.987 for S01 and 0.960 for S02, versus 0.668 for S09. S09's freezing scores often fall below the cutoff even though they generally rank above its non-freezing scores. That is consistent with poor transfer of the selected operating threshold, rather than an absence of predictive information.

For seed 2026, hybrid LR uses a threshold of 0.45 and S09's median freezing score is 0.854. It detects 89.6% of S09's freezing windows. Other hybrid seeds use thresholds 0.35 and 0.60. Different models have different score scales, so these threshold numbers cannot be directly substituted for one another or interpreted as calibrated clinical probabilities.

For the S05 fold, the validation participants are S06 and S07. In seed 2026, hybrid sensitivity is 92.8% and 92.0% on those participants, but falls to 50.7% on S05. The hybrid's freezing-score median shifts from 0.736/0.913 on validation participants to 0.505 on S05, near its 0.50 cutoff. Thus participant transfer problems also affect the hybrid.

![Validation-to-test score transfer](results/diagnostics/score_transfer.png)

Evidence: [score quantiles](results/diagnostics/score_quantiles.csv). The plot illustrates the prespecified first seed; tables contain all three.

## 3. Does the hybrid help when false-positive rates are controlled?

We examined the empirical test ROC curves. The table reports the maximum observed sensitivity with false-positive window rate **at most** each limit, averaged across seeds. These are diagnostic curve summaries using test labels, not newly validated thresholds or deployable performance estimates. No test-selected cutoff is applied to the models.

| Participant | False-positive-rate limit | Handcrafted sensitivity | Hybrid sensitivity |
| --- | --- | --- | --- |
| S09 | 1% | 25.3% | **58.7%** |
| S09 | 5% | 75.8% | **91.4%** |
| S09 | 10% | 91.6% | **96.3%** |
| S05 | 1% | 11.3% | 12.0% |
| S05 | 5% | **43.6%** | 36.6% |
| S05 | 10% | **69.3%** | 54.5% |

At the handcrafted model's original S09 false-positive rate (about 1.19%), the hybrid curve supports 61.9% sensitivity on average versus 32.3% for handcrafted. Therefore S09's improvement cannot be explained solely by allowing more false positives. The improved ROC-AUC also supports better ranking for S09. For S05, the hybrid has lower AUC and lower sensitivity at the 5% and 10% false-positive limits, so changing the cutoff alone would not resolve the observed ranking disadvantage.

![Matched false-positive-rate comparison](results/diagnostics/roc_comparison.png)

Evidence: [matched-FPR table](results/diagnostics/matched_fpr.csv). The plot emphasizes the 0–25% false-positive range; AUC uses the full curve.

## 4. Did the hybrid recover whole freezing episodes?

An episode is counted as detected if at least one retained prediction endpoint is positive inside its original annotated interval `[onset, offset)`. All 27 S09 episodes and all 66 S05 episodes contain at least one retained endpoint. This permissive window-overlap measure is **not** the project's persistence/cooldown cue-controller metric and does not prove that a cue would have been delivered or helped.

| Participant | Handcrafted episodes detected | Hybrid episodes detected, seeds 2026 / 2027 / 2028 |
| --- | --- | --- |
| S09 | 15 / 27 | **23 / 27, 23 / 27, 21 / 27** |
| S05 | **61 / 66** | 51 / 66, 49 / 66, 46 / 66 |

For S09 the hybrid retains every episode detected by handcrafted LR and adds 8, 8, and 6 episodes. Among the same 15 episodes detected by both systems, the median first-positive time is 1.5, 1.5, and 0.5 seconds earlier with the hybrid. This uses trailing-window endpoint times; a positive decision can already be active before the episode, so this is not a causal alert-onset measurement.

For S05 the hybrid loses 11, 13, and 15 handcrafted-detected episodes, while adding only 1, 1, and 0. Among episodes detected by both, the median timing difference is zero for each seed. Its lower apparent latency on a subset should not be interpreted as a benefit when it misses more events.

We also plotted every recording and illustrative zooms using seed 2026. Zooms were selected by an explicit descriptive rule: the longest hybrid-only detected episode for S09, and the longest handcrafted-only detected episode for S05. The S09 example shows a clear handcrafted score rise during freezing that stays below 0.80, while hybrid scores cross their threshold. The S05 example shows handcrafted detection with CNN and hybrid scores remaining low. These selected examples illustrate mechanisms in the scores; they are not representative samples or physiological explanations.

Individual timelines and per-episode rows remain local in `results/diagnostics/local/`. Aggregate evidence: [episode summary](results/diagnostics/episode_summary.csv), [paired episode counts](results/diagnostics/episode_pairs.csv), [latency on common detected episodes](results/diagnostics/common_episode_latency.csv).

## 5. Are extra positives only near episode boundaries?

Using four seconds before onset or after offset as the boundary region, S09's handcrafted model has 24 false-positive windows near episodes and 10 farther away. Hybrid averages 81 near and 36.7 farther away. Extra false positives occur in both regions; its benefit is not free of additional false detections. These are correlated window counts, not counts of false cues or independent errors.

S05's hybrid reduces both categories, from 219 to 169.3 near episodes and from 184 to 77.7 farther away, while missing more actual freezing. See [false-positive locations](results/diagnostics/false_positive_location.csv).

## Conclusion and next controlled experiment

**S09 benefits from better discrimination and a more suitable operating point, whereas S05 suffers from poorer discrimination and score transfer.** The evidence does not justify saying the hybrid is better for everyone or that a specific physiological pattern explains the difference. It also does not quantify a causal percentage attributable to features versus threshold selection.

The next controlled experiment should test **more robust validation-based threshold selection** for both handcrafted and hybrid LR: keep each outer test participant excluded, obtain participant-separated out-of-fold development scores, select thresholds under a predefined objective, and apply them unchanged to the test participant. Refit the CNN encoder, normalization and decoder within each inner training partition; pretraining once on all development participants would leak information into the held-out inner scores. Use identical development splits for both feature approaches and freeze the analysis choices before running all ten outer folds. Because these participants have already informed development, a further result on this dataset remains exploratory; new participants would provide stronger confirmation.

Do not lower the handcrafted cutoff specifically to optimize S09, choose a personalized model using its test labels, or call test-ROC operating points deployment results. If later studying participant-specific calibration, separate calibration recordings from final evaluation recordings explicitly.

## Reproduce and verification

Run `python experiments/hybrid_features/diagnose.py` from the repository root with the experiment environment and trusted local fitted artifacts from `run.py`. A fresh clone does not contain those models or individual predictions; rerun the base experiment locally first if needed. The script checks source/data hashes, reconstructs all six participant/seed model outputs, verifies them against the saved scores and decisions, and checks endpoint alignment with annotations. No retraining or threshold changes occur. See [verification record](results/diagnostics/verification.json).

This report focuses on LR. All seed averages reuse the same participants and correlated overlapping windows; they are not independent participant replications.
