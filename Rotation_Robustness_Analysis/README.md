# What happens when the sensors are put back on differently?

In real life, a patient won't strap the sensors on at exactly the same angle every day. This folder tests whether our freezing-of-gait detector still works when a sensor is taken off and put back on at a different angle. It answers the proposal feedback about sensor removal and reapplication, placement and gravity.

The main notebook's 30-degree stress test only rotated the sensors around the vertical axis, so gravity never moved between axes. Here each sensor is tilted around a random 3D axis, which does move gravity.

Open **[Rotation_Robustness_and_Results.ipynb](Rotation_Robustness_and_Results.ipynb)** for the full methods, outputs and discussion.

![Balanced accuracy vs sensor tilt](rotation_robustness.png)

## How the test works

- We use the same windows as the main notebook: quality checks, causal 20 Hz low-pass filter, 4 s windows with a new decision every 0.5 s, all three sensors.
- One participant is held out at a time. Model settings and thresholds are picked using the other participants only.
- Models are trained once and **not retrained** after the tilt, because a real device can't collect new labeled freezing data every time it's put on.
- Each held-out participant's sensors are tilted 0 to 90 degrees around a random 3D axis (each sensor separately). We repeat every angle with 5 random directions.
- We compare three approaches:
  - **Current model:** our usual 45 features (5 per axis)
  - **Overall-shaking features:** the same 5 features computed on each sensor's total acceleration, ignoring direction (15 features)
  - **Trained with tilted copies:** the current model, trained with 2 extra randomly tilted copies of the training participants

## Results

These numbers come from our Google Colab run.

Balanced accuracy (%), average of the 8 participants who froze, averaged over the 5 random directions. The spread between directions is at most 3.5 points.

| Decoder | Approach | 0 | 15 | 30 | 45 | 60 | 90 degrees |
|---|---|---|---|---|---|---|---|
| LDA | Current model | 79.9 | 79.8 | 77.3 | 74.0 | 69.4 | 62.1 |
| LDA | Overall-shaking | 75.1 | 75.1 | 75.1 | 75.1 | 75.1 | 75.1 |
| LDA | Tilted copies | 79.6 | 79.8 | 78.6 | 77.3 | 75.9 | 74.0 |
| LR | Current model | 79.7 | 78.3 | 72.5 | 66.8 | 60.2 | 53.3 |
| LR | Overall-shaking | 75.8 | 75.8 | 75.8 | 75.8 | 75.8 | 75.8 |
| LR | Tilted copies | 79.9 | 80.2 | 79.5 | 78.0 | 76.1 | 74.5 |

- **The current model breaks when a sensor is tilted.** At 90 degrees, LR is close to guessing (53.3%).
- **It fails quietly.** At 90 degrees, the share of freezing windows caught drops from about 78% to 37% (LDA) and 13% (LR), while false alarms stay low. The device would look fine while missing most freezes.
- **Overall-shaking features don't change with tilt,** but they cost about 4-5 points when the sensor is on correctly.
- **Training with tilted copies works best overall.** It matches the current model at 0 degrees and keeps about 74% at 90 degrees. It helps all 8 participants from 30 degrees on (LR) and from 60 degrees on (LDA).

## Person by person, and S05 vs S09

- With the current model, all 8 participants drop to 50-59% at 90 degrees. With tilted copies, they range from 63.5% to 85.2%, so the gap between people grows.
- **S09:** with tilted copies, stays at 85.2% at 90 degrees and still gets a cue for about 22 of 27 freezes (18-24 depending on the direction), but false cues go up from 1.3 to 3.7 per minute.
- **S05:** with tilted copies, drops to 63.8% and gets a cue for about 30 of 66 freezes at 90 degrees, anywhere from 15 to 50 depending on the direction. The overall-shaking features do better for S05 (74.3%).
- We picked S05 and S09 after seeing the results; they're the same two people the hybrid-feature analysis looked at.

## Limits

We tilted recorded data in software, so this only changes the sensor's angle. It doesn't cover the sensor sliding to a different spot, a looser strap or slipping while walking. We simulated cues only for S05 and S09. Testing with people actually putting the sensors back on would be needed to confirm the results.

## Files

| File | What it is |
|---|---|
| `Rotation_Robustness_and_Results.ipynb` | The full experiment (runs in Google Colab) |
| `rotation_summary.csv` | Main results: average, spread, lowest and highest across the 5 directions |
| `rotation_subject_results.csv` | Every single result, for each participant, model, approach, angle and direction |
| `rotation_paired.csv` | How each approach compares with the current model, person by person |
| `rotation_each_participant_LR.csv` | LR accuracy for each participant at 0 and 90 degrees |
| `zoom_S05_S09_facts.csv`, `zoom_S05_S09_cues.csv` | S05 and S09 details and cue counts |
| `rotation_robustness.png` | The figure above |
| `figures/` | The four figures we used in our presentation |
