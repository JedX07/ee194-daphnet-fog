# Wearable Accelerometer Detection of Freezing of Gait in Parkinson’s Disease

**Participant-separated validation and causal cue simulation**  
Tyler Jung · Misk · Jeddy Xu · Xixa Leka · Jiya Naik

This retrospective computational study evaluates ongoing freezing-of-gait recognition in people with Parkinson’s disease using ankle, thigh and trunk accelerometers from the public Daphnet laboratory recordings. It compares linear discriminant analysis (LDA), logistic regression (LR) and a fixed historical freeze-index reference. Assistance cues are simulated; clinical benefit was not measured.

## Read the research

| Artifact | Purpose |
| --- | --- |
| [Research notebook](Daphnet_FoG_Research.ipynb) | Methods, saved held-out results, figures, computational audit and static replay |
| [Research HTML](Daphnet_FoG_Research.html) | Reading version with code hidden |
| [Presentation](analysis/presentation/Project_Presentation.pptx) | Editable ten-slide scientific presentation |
| [Presentation PDF](analysis/presentation/Project_Presentation.pdf) | Shareable slide deck |
| [Speaker notes](analysis/presentation/SPEAKER_NOTES.md) | Ten-minute presentation plan and technical questions |

The main documents follow **Introduction → Materials and methods → Results → Discussion → Conclusion → Reproducibility**. Opening charts show the recorded signals and participant exposure. The decoder heatmap presents participant-level results; numerical tables retain the detailed evidence later in the research.

## Study design and interpretation

### Response to project feedback

The original proposal feedback asked about generalization across people and sensor removal/reapplication, including placement and gravity. Nested leave-one-participant-out evaluation addresses transfer within this cohort. Sensor reapplication remains only partly explored: the existing 30° rotation mixes x/z while leaving the designated vertical y axis unchanged, so it does not test arbitrary pitch/roll or changed gravity projections. Outage represents missing input, not physical reattachment. The discussion specifies repeated remounting sessions, independent three-dimensional rotations, and held-out participant/session validation as future work. No robustness to physical remounting is claimed.

- **Plot metric:** the decoder heatmap separates balanced accuracy for the eight participants with both classes (panel A) from specificity for S04 and S10, who have no freezes (panel B). Each panel's title and colorbar use the same metric.
- **Accelerometer count and contribution:** three triaxial sensors at the ankle, thigh and trunk provide nine channels. Existing nested comparisons test ankle alone, ankle + thigh, and all three. At 4 s, LDA ROC-AUC is 0.887 / 0.902 / 0.901 and LR is 0.887 / 0.904 / 0.897. These suggest little incremental trunk benefit in the tested configurations, without establishing redundancy or a unique minimal set. Other subsets and sensor-specific availability remain untested.
- **Class metrics:** primary combined-feature LDA ROC-AUC is 0.901 [0.851, 0.935] and LR is 0.897 [0.844, 0.934]. These are participant-macro estimates over the eight participants with both classes, with conditional 95% participant-bootstrap intervals. The notebook includes ROC curves, six-setting AUC, average precision, F1, sensitivity and specificity. See `analysis/tables/sensor_subset_metrics.csv` and `analysis/tables/classifier_roc_curves.csv` for the supporting evidence.

The 17 recordings contain ten participants, 297.09 annotated minutes and 237 freeze episodes. Freezing accounts for 9.7% of annotated time. S04 and S10 have no recorded freezing and contribute specificity and nuisance-cue outcomes, rather than freezing sensitivity.

Raw quality checks precede causal filtering. Samples with an all-zero triaxial sensor vector or any axis above 8,000 mg in magnitude are rejected. This is an artifact heuristic, not a verified hardware limit; a 16-g sensitivity analysis is retained. Gaps reset the filter, windows and cue state. No interpolation reconstructs missing observations. All original events remain in evaluation.

Ten outer leave-one-participant-out folds and three inner grouped folds keep each participant's recordings together. Scaling, model parameters and thresholds are selected using training data. The primary comparison uses combined features, 4-s windows and three sensors. Feature-domain, cue-aware and spectral-sensitivity comparisons are exploratory. Bootstrap intervals resample participants conditional on fitted models.

The primary combined-feature balanced accuracies are 83.1% for LDA and 82.0% for LR; the paired interval does not establish a clear decoder advantage. In the exploratory feature comparison, frequency-only LDA reaches 83.7%. Cue-aware spectral LDA reduces macro false cues from 4.14 to 1.69 per decision-available minute while reducing macro event sensitivity from 79.2% to 65.1%. These outcomes describe different configurations and operating points; they are not interchangeable measures of one system.

The main challenges are participant heterogeneity, class imbalance, unavailable sensor intervals, short-event misses, annotation uncertainty and nuisance-cue burden. Future work requires user-informed operating requirements, independent daily-living validation, target-device measurements and prospective evaluation of assistance benefit.

## Reproduce

Create an isolated Python environment and install dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_project.py
```

The lock records Python 3.14 on Apple Silicon macOS. Other platforms may require compatible versions from `requirements.txt`. `run_project.py` uses the active Python interpreter, executes the notebook using verified cached fits, and regenerates reports, exports and the presentation.

```sh
python run_project.py --refit     # Refit main, feature, spectral and controller studies
python refresh_replay.py        # Refresh replay outputs using existing predictions
python verify_project.py        # Numerical, participant-grid and source checks
python verify_quality_fix.py    # Quality-boundary checks
python verify_engineering.py    # Controller isolation, reference and coverage checks
python verify_spectral.py       # PSD, feature identity and spectral comparison checks
python verify_replay.py         # Replay boundaries and unavailable-interval checks
```

To open the notebook:

```sh
jupyter lab Daphnet_FoG_Research.ipynb
```

Select the **Daphnet FoG** kernel. The notebook defaults to `RUN_EXPERIMENT = False`. The notebook and HTML use static figures and require no live widgets.

## Code and evidence map

| Responsibility | Files |
| --- | --- |
| Ingestion, causal processing, nested fitting and cue scoring | `fog_analysis.py`, `fog_quality.py` |
| Feature comparison and quality sensitivity | `feature_analysis.py`, `fog_robustness.py` |
| Cue-aware tuning and frozen sensor stresses | `engineering_analysis.py` |
| Clock/causality checks and spectral sensitivity | `signal_checks.py`, `spectral_analysis.py` |
| Figures and scientific reports | `fog_report.py`, `quality_report.py`, `engineering_report.py`, `spectral_report.py` |
| Notebook validation and research figures | `build_notebook.py`, `research_integration.py` |
| Static replay rendering | `replay_plot.py`, `refresh_replay.py` |
| Exports, slide deck and sharing archive | `export_results.py`, `build_presentation.py`, `package_project.py` |

`analysis/tables/` contains participant, fold, event, cue, availability and computational results. Parquet files contain extracted features and held-out predictions; `analysis/figures/` contains PNG figures. `analysis/environment.json`, `analysis/code_manifest.json` and `requirements-lock.txt` record runtime and source provenance. The original dataset documentation is retained in `README`.

Specialist interpretations are in [DATA_QUALITY.md](analysis/DATA_QUALITY.md), [ENGINEERING_RESULTS.md](analysis/ENGINEERING_RESULTS.md), [SIGNAL_METHODS.md](analysis/SIGNAL_METHODS.md) and [REPLAY_VISUALIZATION.md](analysis/REPLAY_VISUALIZATION.md).

## Packaging and original materials


`package_project.py` can create a current complete sharing archive. Existing archives are not automatically republished when documents change. No external submission or publication has been performed.

## Attribution and research status

Bächlin M, Plotnik M, Roggen D, et al. *Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom.* IEEE Transactions on Information Technology in Biomedicine. 2010;14(2):436–446. Dataset DOI: 10.24432/C56K78.

This project uses the supplied de-identified public release and adds no participants or interventions. OpenAI Codex assisted code, document review, figures and drafting. Research formatting does not establish peer review, external validation or clinical readiness.
