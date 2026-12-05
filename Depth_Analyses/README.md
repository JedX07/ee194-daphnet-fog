# Depth analyses: CNN as decoder, voluntary stops, decision cost

This folder:

1. **Tests the CNN as the decoder.** The same 3,649-parameter CNN is tested as the decoder, as a fixed feature extractor + logistic regression, untrained (control), and combined with handcrafted features. All use the same 7/2/1 participant splits.
2. **Checks whether standing still is mistaken for freezing.** Windows are sorted by ankle movement (0.05 g cut-off, independent of sensor angle) into standing still, walking/turning, freezes with movement and freezes with little movement.
3. **Measures the cost of one decision:** time, arithmetic and model size.

It uses the same windows, quality checks and held-out participants as the rest of the project.

Open `Depth_Analyses.ipynb` in Google Colab, choose Runtime, then Run all, and upload a zip of this repository when asked. It takes about 10 minutes on CPU.

## Main results

| Approach | Balanced accuracy (8 people) | AUC | Freezes cued (of 237) |
|---|---|---|---|
| Handcrafted + LDA | 80.0% | 0.893 | 193 |
| Handcrafted + LR | 80.6% | 0.882 | 193 |
| CNN decoder (end-to-end) | 73.7% | 0.890 | 146 |
| CNN features + LR | 74.8% | 0.891 | 146 |
| Untrained CNN features + LR | 66.9% | 0.766 | 157 (10.6 false cues/min) |
| Hybrid + LR | 76.6% | 0.904 | 156 |

- Voluntary standing was flagged as freezing in 13.8% of windows, compared with 26.6% for walking/turning.
- Freezes with ankle motion were detected in 82.7% of windows; freezes with little ankle motion (akinetic) in only 51.4%.
- S08's freezes look like standing still (AUC 0.34).

Files: `decoder_comparison.csv`, `decoder_each_participant.csv`, `decoder_cue_replay.csv`, `voluntary_stop_flag_rates.csv`, `voluntary_stop_auc.csv`, `decision_cost.csv`, `figures/`.

## Report figures

`make_report_figures.py` redraws Figures 1, 4 and 5 of the final report from the saved result tables (Figure 1 is our earlier pipeline diagram; the report uses a simpler version). Run it from the repository root:

```
python Depth_Analyses/make_report_figures.py
```

The figures are saved in `report_figures/`.
