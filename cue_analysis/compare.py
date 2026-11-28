"""Compare original and transferred cue rules on frozen handcrafted/hybrid LR.

No CNN training, fitting, cutoff selection or cue-rule tuning occurs here.
Each model retains its own validation-selected LR cutoff. Transferred rules
were selected for a different LDA pipeline using the other nine participants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from .cue_engine import (KEYS, GROUPS, CONDITIONS, MACRO_METRICS, COUNT_METRICS,
        require, binary, close, cue_flags, decision_event_ids, score_condition,
        seed_summaries, mechanics_checks)
except ImportError:
    from cue_engine import (KEYS, GROUPS, CONDITIONS, MACRO_METRICS, COUNT_METRICS,
        require, binary, close, cue_flags, decision_event_ids, score_condition,
        seed_summaries, mechanics_checks)

HERE = Path(__file__).resolve().parent
SEEDS = [2026, 2027, 2028]
FEATURES = ['Handcrafted', 'Hybrid']
MATCH_KEYS = ['subject', 'run', 'block', 'time']
PAIRS = [('B', 'A'), ('C', 'A'), ('D', 'C'), ('D', 'B'), ('D', 'A')]


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def window_metrics(y, score, prediction):
    y, p = binary(y, 'truth'), binary(prediction, 'prediction')
    tp, tn = int((y & p).sum()), int((~y & ~p).sum())
    fp, fn = int((~y & p).sum()), int((y & ~p).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ranks = pd.Series(np.asarray(score)).rank(method='average').to_numpy()
    auc = ((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) /
           (y.sum() * (~y).sum())) if y.any() and (~y).any() else np.nan
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, sensitivity=sens, specificity=spec,
                balanced_accuracy=(sens + spec) / 2, roc_auc=float(auc))


def aggregate(subjects):
    keys = ['condition', 'model', 'rule', 'detector', 'controller', 'subject']
    numeric = subjects.select_dtypes(include='number').columns.difference(['seed'])
    means = subjects.groupby(keys, sort=True)[list(numeric)].mean().reset_index()
    nseed = subjects.groupby(keys, sort=True).seed.nunique().rename('n_seeds').reset_index()
    means = means.merge(nseed, on=keys, validate='one_to_one')
    latency_seeds = subjects.groupby(keys, sort=True).median_latency_s.count().rename('latency_seed_count').reset_index()
    means = means.merge(latency_seeds, on=keys, validate='one_to_one')
    rows = []
    for condition, p in means.groupby('condition', sort=True):
        row = dict(condition=condition, model=p.model.iloc[0], rule=p.rule.iloc[0],
            detector=p.model.iloc[0], controller=p.rule.iloc[0],
            n_seeds=len(SEEDS), n_subjects=len(p), n_event_subjects=int((p.events > 0).sum()),
            n_short_event_subjects=int((p.short_events > 0).sum()),
            n_latency_subjects=int(p.median_latency_s.notna().sum()),
            aggregation='Mean seeds within participant, then equal participant mean')
        row.update({name:float(p[name].mean()) for name in MACRO_METRICS})
        for name in COUNT_METRICS:
            row['mean_' + name + '_per_seed'] = float(p[name].sum())
        row.update(events_per_seed=int(p.events.sum()),
            available_minutes_per_seed=float(p.available_minutes.sum()),
            pooled_decision_coverage=float(p.available_minutes.sum() / p.minutes.sum()),
            pooled_event_sensitivity=float(p.events_detected.sum() / p.events.sum()),
            pooled_false_cues_per_available_minute=float(p.false_cues.sum() / p.available_minutes.sum()),
            participants_above_2=int((p.false_cues_per_available_minute > 2).sum()),
            max_participant_mean_false_cues_per_available_minute=float(p.false_cues_per_available_minute.max()))
        rows.append(row)
    return means, pd.DataFrame(rows)


def contrasts(subjects, events):
    metrics = ['event_sensitivity', 'false_cues_per_available_minute', 'median_latency_s',
               'repeat_cues_per_available_minute', 'cue_precision']
    designs = [(f'{new}-{old}', {new:1, old:-1}) for new, old in PAIRS]
    designs.append(('D-C-B+A', {'D':1, 'C':-1, 'B':-1, 'A':1}))
    rows = []
    for metric in metrics:
        pivot = subjects.pivot(index=['seed', 'subject'], columns='condition', values=metric)
        for name, weights in designs:
            complete = pivot[list(weights)].dropna()
            delta = sum(complete[c] * weight for c, weight in weights.items())
            person_means = delta.groupby(level='subject').mean()
            rows.append(dict(contrast=name, metric=metric, participants=len(person_means),
                participant_seed_pairs=len(delta),
                mean_paired_difference=float(person_means.mean()) if len(person_means) else np.nan,
                interpretation='Paired participant-seed differences, seeds averaged within participant; '
                  + ('conditional on potentially different hit-event sets' if metric == 'median_latency_s' else 'descriptive')))
    episode_rows, detail_rows = [], []
    for seed in SEEDS:
        data = events[events.seed == seed]
        for new, old in PAIRS:
            a = data[data.condition == old].set_index('event_id')
            b = data[data.condition == new].set_index('event_id').loc[a.index]
            require(a.subject.equals(b.subject), 'Paired episode identities differ')
            both = a.detected & b.detected
            delta = b.loc[both, 'latency_s'] - a.loc[both, 'latency_s']
            match = pd.DataFrame(dict(subject=a.loc[both, 'subject'], delta=delta))
            person_delta = match.groupby('subject').delta.mean()
            episode_rows.append(dict(seed=seed, contrast=f'{new}-{old}', total_events=len(a),
                both=int(both.sum()), old_only=int((a.detected & ~b.detected).sum()),
                new_only=int((~a.detected & b.detected).sum()), neither=int((~a.detected & ~b.detected).sum()),
                matched_delay_events=len(delta), matched_delay_participants=len(person_delta),
                matched_delay_pooled_mean_s=float(delta.mean()),
                matched_delay_pooled_median_s=float(delta.median()),
                matched_delay_mean_participant_mean_s=float(person_delta.mean()),
                earlier=int((delta < -1e-9).sum()), same=int((delta.abs() <= 1e-9).sum()),
                later=int((delta > 1e-9).sum())))
            for event_id in a.index:
                ar, br = a.loc[event_id], b.loc[event_id]
                status = ('both' if ar.detected and br.detected else 'old_only' if ar.detected
                          else 'new_only' if br.detected else 'neither')
                detail_rows.append(dict(seed=seed, contrast=f'{new}-{old}', event_id=event_id,
                    subject=ar.subject, run=ar.run, onset=ar.onset, offset=ar.offset,
                    duration=ar.duration, outcome=status, old_latency_s=ar.latency_s,
                    new_latency_s=br.latency_s,
                    difference_s=br.latency_s-ar.latency_s if status == 'both' else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(episode_rows), pd.DataFrame(detail_rows)


def published_comparison(subjects, current_metrics, source):
    """Report CPU/environment reproduction differences; do not require equality."""
    published_cues = read_csv(source/'published_subject_metrics.csv')
    published_windows = read_csv(source/'published_all_metrics.csv')
    rows = []
    for r in subjects[subjects.condition.isin(['A', 'C'])].itertuples():
        feature = 'Handcrafted' if r.condition == 'A' else 'Hybrid'
        prior = published_cues[(published_cues.seed == r.seed) &
            (published_cues.subject == r.subject) & (published_cues.model == feature)]
        require(len(prior) == 1, 'Missing/duplicate published fixed-rule metrics')
        prior = prior.iloc[0]
        for name in ['false_cues', 'cues', 'events_detected', 'event_sensitivity',
                     'false_cues_per_available_minute', 'median_latency_s']:
            a, b = float(prior[name]), float(getattr(r, name))
            rows.append(dict(kind='fixed_rule', seed=r.seed, subject=r.subject, model=r.model,
                metric=name, published=a, current=b, difference=b-a,
                equal=bool(np.isclose(a, b, atol=1e-9, rtol=1e-10, equal_nan=True))))
    for r in current_metrics[current_metrics.features.isin(FEATURES) & current_metrics.decoder.eq('LR')].itertuples():
        prior = published_windows[(published_windows.seed == r.seed) & (published_windows.subject == r.subject)
            & published_windows.features.eq(r.features) & published_windows.decoder.eq('LR')]
        require(len(prior) == 1, 'Missing/duplicate published window metrics')
        prior = prior.iloc[0]
        for name in ['threshold', 'tp', 'tn', 'fp', 'fn', 'sensitivity', 'specificity', 'balanced_accuracy', 'roc_auc']:
            a, b = float(prior[name]), float(getattr(r, name))
            rows.append(dict(kind='window', seed=r.seed, subject=r.subject, model=r.features+' LR',
                metric=name, published=a, current=b, difference=b-a,
                equal=bool(np.isclose(a, b, atol=1e-9, rtol=1e-10, equal_nan=True))))
    return pd.DataFrame(rows)


def run_analysis(source: Path, output: Path, predictions: Path | None = None,
                 metrics: Path | None = None) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    predictions = Path(predictions).resolve() if predictions else source/'predictions'
    metrics_path = Path(metrics).resolve() if metrics else source/'metrics.csv'
    require(output != source and output != predictions, 'Output must not replace input folders')
    static_names = ['decision_metadata.parquet', 'annotated_events.csv', 'recording_audit.csv',
                    'cue_settings.csv', 'published_subject_metrics.csv', 'published_all_metrics.csv']
    required = [source/name for name in static_names] + [metrics_path]
    for path in required:
        require(path.is_file(), f'Missing input: {path}')
    frame = pd.read_parquet(source/'decision_metadata.parquet').reset_index(drop=True)
    require(set(KEYS+['y', 'coverage_s']).issubset(frame.columns), 'Missing metadata columns')
    require(len(frame) == 33486 and not frame.duplicated(KEYS).any(), 'Unexpected decision identity/count')
    require(not frame[KEYS+['y', 'coverage_s']].isna().any().any(), 'Missing metadata values')
    require((frame.coverage_s > 0).all(), 'Invalid decision coverage')
    frame['y'] = binary(frame.y, 'endpoint labels')
    people = sorted(frame.subject.unique())
    require(people == [f'S{i:02d}' for i in range(1, 11)], 'Unexpected participant set')
    prediction_files = [predictions/str(seed)/person/'predictions.csv.gz' for seed in SEEDS for person in people]
    for path in prediction_files:
        require(path.is_file(), f'Missing frozen prediction file: {path}')
    events = read_csv(source/'annotated_events.csv')
    if 'event_id' not in events:
        events.insert(0, 'event_id', np.arange(len(events)))
    require(len(events) == 237 and np.array_equal(events.event_id, np.arange(237)), 'Unexpected original event IDs')
    require((events.offset > events.onset).all(), 'Invalid event interval')
    audit = read_csv(source/'recording_audit.csv')
    setting_table = read_csv(source/'cue_settings.csv')
    require(len(setting_table) == 10 and not setting_table.subject.duplicated().any(), 'Invalid transferred settings')
    settings = {}
    for r in setting_table.itertuples():
        require(float(r.votes).is_integer() and int(r.votes) in [1,2,3] and r.cooldown_s in [2,4,8],
                'Unexpected frozen rule setting')
        settings[r.subject] = (int(r.votes), float(r.cooldown_s))
    require(set(settings) == set(people), 'Transferred settings do not cover all test participants')
    original = {s:(2, 2.) for s in people}
    metric_table = read_csv(metrics_path)
    selected = metric_table[metric_table.features.isin(FEATURES) & metric_table.decoder.eq('LR')]
    require(len(selected) == 60 and not selected.duplicated(['seed','subject','features']).any(),
            'Expected 60 selected LR fold records')
    require(set(selected.seed) == set(SEEDS), 'Unexpected seed set')
    event_ids = decision_event_ids(frame, events)
    require(np.array_equal(event_ids >= 0, frame.y.to_numpy()), 'Canonical labels do not match original event clock')
    require(mechanics_checks(), 'Controller mechanism checks failed')
    subjects_all, events_all, cues_all, windows_all = [], [], [], []
    for seed in SEEDS:
        model_frames = {name:frame.copy() for name in FEATURES}
        for f in model_frames.values():
            f['probability'] = np.nan
            f['prediction'] = False
        for person in people:
            indices = frame.index[frame.subject.eq(person)]
            canonical = frame.loc[indices]
            saved = read_csv(predictions/str(seed)/person/'predictions.csv.gz')
            require(len(saved) == len(canonical) and not saved.duplicated(MATCH_KEYS).any(),
                    f'Unexpected saved window identities: {seed}/{person}')
            expected_keys = pd.MultiIndex.from_frame(canonical[MATCH_KEYS])
            saved = saved.set_index(MATCH_KEYS)
            require(saved.index.is_unique and set(saved.index) == set(expected_keys),
                    f'Unmatched decision keys: {seed}/{person}')
            saved = saved.loc[expected_keys]
            require(np.array_equal(binary(saved.y, 'saved labels'), canonical.y.to_numpy()),
                    f'Endpoint label mismatch: {seed}/{person}')
            for name in FEATURES:
                choice = selected[(selected.seed == seed) & selected.subject.eq(person) & selected.features.eq(name)]
                require(len(choice) == 1, 'Missing LR cutoff record')
                choice = choice.iloc[0]
                score = saved[f'{name}_LR_score'].to_numpy(float)
                pred = binary(saved[f'{name}_LR_prediction'], 'saved binary output')
                require(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(), 'Invalid LR scores')
                require(np.array_equal(score >= choice.threshold, pred), 'Binary decisions disagree with own LR cutoff')
                model_frames[name].loc[indices, 'probability'] = score
                model_frames[name].loc[indices, 'prediction'] = pred
                measured = window_metrics(canonical.y, score, pred)
                for field, value in measured.items():
                    close(value, choice[field], f'{seed}/{person}/{name}/{field}')
                windows_all.append(dict(seed=seed, subject=person, features=name, decoder='LR',
                    parameter=choice.parameter, threshold=choice.threshold, **measured))
        for condition in CONDITIONS:
            name = 'Handcrafted' if condition in ['A', 'B'] else 'Hybrid'
            f = model_frames[name]
            rule = original if condition in ['A', 'C'] else settings
            flags = cue_flags(f, rule)
            changed = f.copy(); changed['y'] = ~changed.y
            require(np.array_equal(flags, cue_flags(changed, rule)), 'Cue generation depends on labels')
            stop = len(f)//2
            require(np.array_equal(flags[:stop], cue_flags(f.iloc[:stop], rule)), 'Prefix causality check failed')
            changed = f.copy(); changed.loc[stop:, 'prediction'] = ~binary(changed.loc[stop:, 'prediction'], 'future decisions')
            require(np.array_equal(flags[:stop], cue_flags(changed, rule)[:stop]), 'Future decisions affect earlier cues')
            sr, er, cr = score_condition(seed, condition, f, flags, events, audit, event_ids)
            require(len(sr) == 10 and len(er) == 237, 'Dropped participant or original event')
            subjects_all.append(sr); events_all.append(er); cues_all.append(cr)
    subjects = pd.concat(subjects_all, ignore_index=True)
    episodes = pd.concat(events_all, ignore_index=True)
    cues = pd.concat(cues_all, ignore_index=True)
    window_table = pd.DataFrame(windows_all)
    seed_table = seed_summaries(subjects)
    require(seed_table.events.eq(237).all() and seed_table.n_subjects.eq(10).all(), 'Unmatched evaluation sets')
    close(seed_table.available_minutes, np.repeat(seed_table.available_minutes.iloc[0], len(seed_table)), 'Exposure equality')
    participant_means, summary = aggregate(subjects)
    contrast_table, paired, paired_details = contrasts(subjects, episodes)
    reproduction = published_comparison(subjects, metric_table, source)
    pooled_cols = ['seed','condition','model','rule','events','events_detected','events_observable',
        'short_events','short_events_detected','cues','false_cues','within_event_cues','repeated_cues',
        'available_minutes','pooled_event_sensitivity','pooled_false_cues_per_available_minute']
    output.mkdir(parents=True, exist_ok=True)
    for filename, data in [('summary.csv', summary), ('participant_means.csv', participant_means),
        ('subject_metrics.csv', subjects), ('seed_summary.csv', seed_table),
        ('pooled_counts.csv', seed_table[pooled_cols]), ('contrasts.csv', contrast_table),
        ('paired_episode_changes.csv', paired), ('reproduction.csv', reproduction),
        ('window_metrics.csv', window_table)]:
        data.to_csv(output/filename, index=False)
    episodes.to_csv(output/'event_outcomes.csv.gz', index=False, compression='gzip')
    cues.to_csv(output/'cues.csv.gz', index=False, compression='gzip')
    paired_details.to_csv(output/'paired_episode_details.csv.gz', index=False, compression='gzip')
    report = dict(status='passed', created_utc=datetime.now(timezone.utc).isoformat(),
        source=str(source), output=str(output), predictions=str(predictions), metrics=str(metrics_path),
        seeds=SEEDS, participants=people, decisions_per_seed=len(frame), original_events_per_seed=len(events),
        subject_condition_seed_rows=len(subjects), event_condition_seed_rows=len(episodes),
        cue_rows=len(cues), conditions={c:dict(model=m, rule=r) for c,(m,r) in CONDITIONS.items()},
        all_events_observable=bool(episodes.observable.all()),
        source_alignment='Exact key, label and own-cutoff agreement for all 30 prediction files',
        frozen_output_confusions_and_auc_match_metrics=True,
        labels_do_not_generate_cues=True, prefix_and_future_invariance=True,
        original_event_boundaries='onset inclusive; offset exclusive; all original episodes retained',
        state_resets='Every subject/run/valid-block boundary; negatives reset streak only',
        source_rules={s:dict(persistence=v, cooldown_s=c) for s,(v,c) in settings.items()},
        aggregation='Average seeds within each participant, then average participants; seeds are not independent people',
        published_comparison_rows=len(reproduction),
        published_comparison_differing_rows=int((~reproduction.equal).sum()),
        published_exact_match=bool(reproduction.equal.all()),
        reproduction_note='Published differences are reported, not treated as a failure; matched regenerated models are compared',
        no_training_or_tuning=True, no_resampling_or_significance_tests=True,
        transfer_scope='LDA-selected P/C transferred by held-out fold; no LDA cutoff transferred; not hybrid-optimized',
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
        code_hashes={p.name:sha256(p) for p in [Path(__file__), HERE/'cue_engine.py']},
        input_hashes={str(p):sha256(p) for p in required+prediction_files})
    (output/'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE/'source_snapshot')
    parser.add_argument('--output', type=Path, default=HERE/'results')
    parser.add_argument('--predictions', type=Path, help='Optional complete regenerated prediction directory')
    parser.add_argument('--metrics', type=Path, help='Optional regenerated all_metrics.csv')
    args = parser.parse_args()
    report = run_analysis(args.source, args.output, args.predictions, args.metrics)
    print(json.dumps({k:report[k] for k in ['status','output','cue_rows','published_exact_match',
                                           'published_comparison_differing_rows']}, indent=2))


if __name__ == '__main__':
    main()
