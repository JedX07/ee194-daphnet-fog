"""Refresh static replay figures and saved notebook images without widgets or refitting."""
from pathlib import Path
import base64
import hashlib
import json
import os
import nbformat
import matplotlib.pyplot as plt
import pandas as pd
from fog_analysis import ROOT, OUT


def refresh():
    os.chdir(ROOT)
    paths = [OUT / name for name in [
        'out_of_subject_predictions.parquet', 'feature_approach_predictions.parquet',
        'engineering_predictions.parquet',
    ]]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    from replay_plot import make_replay_figure, plot_comparison, comparison_thresholds
    make_replay_figure()
    pred = pd.read_parquet(OUT / 'engineering_predictions.parquet')
    events = pd.read_csv(OUT / 'tables/annotated_events.csv')
    event = events[events.run == 'S01R01'].iloc[0]
    figure = plot_comparison(
        pred[pred.condition == 'original'], events, 'S01R01',
        event.onset - 8, event.offset + 8, comparison_thresholds('S01'),
        'Fixed first event · S01R01 · held-out scores and frozen cues', time_origin=event.onset,
    )
    figure.savefig(OUT / 'figures/cue_aware_replay.png', dpi=200, bbox_inches='tight')
    plt.close(figure)
    from verify_replay import verify_replay
    verify_replay()
    path = ROOT / 'Daphnet_FoG_Research.ipynb'
    notebook = nbformat.read(path, as_version=4)
    updated = []
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != 'code':
            continue
        for name in ['replay', 'cue_aware_replay']:
            if f'figures/{name}.png' in cell.source:
                data = base64.b64encode((OUT / f'figures/{name}.png').read_bytes()).decode()
                cell.outputs = [nbformat.v4.new_output('display_data', data={
                    'image/png': data, 'text/plain': f'Static {name.replace("_", " ")} figure.',
                })]
                cell.metadata.pop('execution', None)
                updated.append(index + 1)
    notebook.metadata.pop('widgets', None)
    nbformat.write(notebook, path)
    from build_presentation import make_presentation
    from export_results import export_results
    make_presentation()
    export_results()
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert before == after, 'Rendering must not change predictions.'
    (OUT / 'replay_refresh.json').write_text(json.dumps({
        'mode': 'Refresh static replay images; other saved numerical outputs retained.',
        'refreshed_notebook_cells': updated, 'unchanged_prediction_hashes': after,
    }, indent=2) + '\n')
    print('Static replay graphics, presentation and HTML refreshed; fitted predictions unchanged.')


if __name__ == '__main__':
    refresh()
