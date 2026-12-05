# Wearable detection of freezing of gait

Participant-separated evaluation and causal assistance-cue simulation using the Daphnet accelerometer recordings.

**Authors:** Tyler Jung, Misk, Jeddy Xu, Xixa Leka, Jiya Naik.

## Start here

Open [Daphnet_FoG_Research.ipynb](Daphnet_FoG_Research.ipynb) on GitHub to read the saved results and static figures. Download [the standalone HTML](Daphnet_FoG_Research.html) and open it in a browser for an alternative reading view. Neither requires interactive widgets.

- [Extended manuscript](analysis/MANUSCRIPT.md)
- [Presentation slides](analysis/presentation/Project_Presentation.pptx) and [PDF](analysis/presentation/Project_Presentation.pdf)
- [Detailed methods and evidence map](RESEARCH_README.md)
- [Runtime verification](analysis/runtime_verification.json)
- [Sensor tilt test](Rotation_Robustness_Analysis/)
- [CNN decoder, standing-still and cost tests](Depth_Analyses/)
- [Misk: hybrid handcrafted + CNN features](https://github.com/JedX07/ee194-daphnet-fog/tree/experiment/hybrid-cnn-handcrafted/experiments/hybrid_features) — methods, saved results, and reproduction instructions on the `experiment/hybrid-cnn-handcrafted` branch.
- [Jeddy Xu: matched cue-rule analysis](https://github.com/JedX07/ee194-daphnet-fog/tree/cue-rule-analysis/cue_analysis) — [executed notebook](https://github.com/JedX07/ee194-daphnet-fog/blob/cue-rule-analysis/cue_analysis/Cue_Rule_Analysis.ipynb), frozen input predictions, and results comparing handcrafted and hybrid LR under the original and transferred cue rules.

These two contributions are on separate branches and are not included in a download of `main`. Follow the links above to inspect them, or select the corresponding branch before downloading its code and results.

## What this project evaluates

The pipeline replays ankle, thigh and trunk acceleration, applies sample quality gates and causal filtering, extracts time/frequency features, compares LDA and logistic regression with a fixed freeze-index reference, and simulates assistance cues. Nested leave-one-participant-out evaluation keeps participant recordings together during training, validation and testing.

The dataset contains **17 recordings, 10 participants, 297.09 annotated minutes and 237 freezing episodes**. Eight participants have both classes; two have no annotated freezing.

| Primary combined-feature model, 4 s / three sensors | ROC-AUC: eight eligible participants | Balanced accuracy: eight participants with both classes |
| --- | --- | --- |
| LDA | 0.901 | 79.86% |
| Logistic regression | 0.897 | 79.75% |

The notebook also reports an available-class average across all ten participants: **83.14% for LDA and 82.02% for LR**. That convention substitutes specificity for the two participants without freezing. It is distinct from the eight-participant balanced accuracy above. Participants without freezing remain in specificity, nuisance-cue and availability outcomes.

The exploratory cue-aware spectral LDA controller reduces participant-macro false cues from **4.14 to 1.69 per decision-available minute**, while event sensitivity falls from **79.2% to 65.1%**. These describe the frequency-feature controller comparison, not the primary combined-feature models.

This is a retrospective laboratory proof of concept. Cues are simulated; assistance benefit, independent daily-living generalization, and physical sensor reattachment were not established. Bootstrap intervals condition on saved fitted models.

## Follow-up analyses

Two folders build on the main notebook, using the same windows and held-out participants.

**[Rotation_Robustness_Analysis/](Rotation_Robustness_Analysis/):** tilts each held-out person's sensors in software (0-90 degrees) to mimic putting a sensor back on at a different angle. At 90 degrees, logistic regression drops from 79.7% to 53.3% balanced accuracy without any extra false alarms to warn the user. Training on tilted copies of the data recovers most of it (74.5%).

**[Depth_Analyses/](Depth_Analyses/):**
- Tests the CNN as the decoder: it ranks windows well (AUC 0.89), but reaches only 73.7% balanced accuracy, against 80.6% for handcrafted logistic regression.
- Checks whether standing still is mistaken for freezing: only 13.8% of standing windows were flagged, but freezes with almost no movement were often missed (51.4% detected).
- Measures the cost of one decision (time, arithmetic and memory).

## Install and open

Tested with Python 3.14 on Apple Silicon macOS. Create an environment inside the extracted repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m ipykernel install --sys-prefix --name daphnet-fog --display-name "Daphnet FoG"
python -m jupyterlab Daphnet_FoG_Research.ipynb
```

On Windows, activate with `.venv\Scripts\activate` instead. Select the **Daphnet FoG** kernel. `requirements-lock.txt` records versions in the verified environment; other Python/platform combinations may need the less restrictive `requirements.txt`.

The notebook defaults to `RUN_EXPERIMENT = False` and includes its saved outputs. Keep the repository folders together and open the notebook with the repository root as the working directory.

## Verify or reproduce

### CNN companion notebooks

The root requirements include PyTorch for the CNN notebooks (CPU supported; GPU optional). PyTorch is resolved for your platform rather than pinned to the historical core-analysis environment. If a pinned dependency is unavailable, use `python -m pip install -r requirements.txt`.

Open `CNN+LDA:LR_Analysis/CNN_Regularized_and_Results.ipynb` locally from the repository root or its analysis folder. In Google Colab, run the setup cells and upload either a GitHub repository ZIP or `colab_inputs.zip` when prompted. The notebook finds nested ZIP folders automatically and does not require Google Drive. It checks dependencies and the presence of all 17 recordings before training.

Run cells in order to reproduce the analysis. Full execution retrains the CNNs across ten held-out participants and can take substantially longer than setup. New models and results go to `cnn_runs/<UTC timestamp>/`; download this folder before ending a Colab session. The notebook retains historical outputs for reading; they are not results from the setup-only verification.

### Main pipeline

```sh
python verify_all.py
python run_project.py
python run_project.py --refit
```

`verify_all.py` checks original source hashes, feature/prediction grids, ROC-AUC, quality bounds, event retention, controller isolation, spectral identities, causal timing, replay boundaries, and notebook validity. It writes `analysis/runtime_verification.json`. It does not require the removed project-report documents.

`run_project.py` executes the maintained notebook with the active Python interpreter and refreshes the HTML, manuscript, figures and presentation. The default reuses cached fits when their signatures match. `--refit` recomputes the model studies and can take considerably longer. `build_notebook.py` validates and exports the maintained notebook; it does not reconstruct historical notebook sections.

## Edit and rerun the notebook

Keep this repository together: the notebook imports the included Python modules and reads the supplied `dataset/` and `analysis/` folders. In VS Code or JupyterLab, open the repository folder and select the environment where you installed the requirements.

After editing notebook cells, restart the kernel and run all cells in order. With `RUN_EXPERIMENT = False`, the notebook reuses saved fitted results. If you change preprocessing, features, model parameters or evaluation settings, use `python run_project.py --refit` to recompute the studies rather than interpreting old cached results as new experiments. Refitting can take substantially longer.

[Notebook execution verification](analysis/notebook_execution_verification.json) records a full rerun from an extracted copy of the sharing archive, including a test edit. It describes the tested environment and verification scope; other Python/platform combinations have not been tested here.

## Repository contents

```text
Daphnet_FoG_Research.ipynb   Maintained notebook with saved results
Daphnet_FoG_Research.html    Standalone reading copy
*_analysis.py              Feature extraction, nested fitting and evaluation
fog_quality.py             Sample gating and gap handling
analysis/tables/            Numerical evidence and fold audits
analysis/*.parquet         Features and held-out predictions
analysis/figures/           Static PNG figures
analysis/presentation/      Slide deck and speaker notes
Rotation_Robustness_Analysis/  Sensor tilt test
Depth_Analyses/             CNN decoder, standing-still and cost tests
dataset/                    Original Daphnet recordings
doc/ and scripts/           Original dataset documentation and MATLAB code
```

The `.gitignore` excludes environments, caches, logs, local settings, archives and historical document/widget builders. Saved research evidence is included so readers can inspect and verify the results without refitting.

## Dataset attribution and provenance

Original dataset: Daphnet Freezing of Gait, DOI **10.24432/C56K78**. The supplied [dataset README](README) retains its attribution and usage statement. Original file hashes are in [source_inventory.csv](analysis/tables/source_inventory.csv).

Bächlin M, Plotnik M, Roggen D, et al. *Wearable Assistant for Parkinson’s Disease Patients With the Freezing of Gait Symptom.* IEEE Transactions on Information Technology in Biomedicine. 2010;14(2):436–446.

Original dataset files, supplied documentation and third-party material retain their original terms. No new repository-wide license is assigned by this packaging step. OpenAI Codex and Anthropic's Claude assisted with code, analysis review, figures, documentation, and packaging.
