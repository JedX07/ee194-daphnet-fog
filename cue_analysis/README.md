# Cue-rule analysis

I compare the matched handcrafted and hybrid LR detectors, each paired with the original and transferred cue rules. The hybrid uses the existing original CNN feature extractor. CNN-only results provide supporting context.

- [Notebook](Cue_Rule_Analysis.ipynb): executed comparison and figures.
- [Team summary](TEAM_SUMMARY.md): contribution, methods and findings.
- `compare.py` and `cue_engine.py`: cue replay and scoring.
- `source_snapshot/`: frozen predictions, annotations, cue settings and provenance.
- `results/`: participant metrics, episode counts, cue logs and verification.

All four cue conditions use the same locally regenerated prediction set. Each detector retains its validation-selected threshold.
