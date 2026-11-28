"""Causal frozen-prediction cue replay and original-episode scoring.

Core controller/scoring adapted from the independently verified four-condition
replay. This module never fits a model or chooses a threshold/controller.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ['subject', 'run', 'block', 'reference_block', 'time']
GROUPS = ['subject', 'run', 'block']
CONDITIONS = {
    'A': ('Handcrafted LR', 'Original rule'),
    'B': ('Handcrafted LR', 'Transferred rule'),
    'C': ('Hybrid LR', 'Original rule'),
    'D': ('Hybrid LR', 'Transferred rule'),
}
MACRO_METRICS = [
    'event_sensitivity', 'false_cues_per_available_minute', 'median_latency_s',
    'false_cues_per_minute', 'false_cues_per_nonfreeze_minute', 'cue_precision',
    'decision_coverage', 'cues_per_available_minute',
    'repeat_cues_per_available_minute', 'short_event_sensitivity',
]
COUNT_METRICS = [
    'cues', 'false_cues', 'within_event_cues', 'repeated_cues',
    'events_with_repeated_cues', 'events', 'events_detected', 'events_observable',
    'short_events', 'short_events_detected', 'decisions', 'valid_blocks',
]


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def binary(values, name):
    values = np.asarray(values)
    require(pd.notna(values).all() and np.isin(values, [0, 1, False, True]).all(),
            f'{name} must contain finite binary values')
    return values.astype(bool)


def close(actual, expected, name):
    try:
        np.testing.assert_allclose(np.asarray(actual, dtype=float),
                                   np.asarray(expected, dtype=float),
                                   atol=1e-9, rtol=1e-10, equal_nan=True)
    except AssertionError as exc:
        raise ValueError(f'Validation failed: {name}\n{exc}') from exc


def cue_flags(frame, settings):
    """Read decisions, times and block IDs only; labels never generate cues.

    Negatives reset the positive streak only. Votes accumulate during cooldown
    and after a cue. Both state variables reset at each valid-block boundary.
    """
    pred = binary(frame['prediction'], 'prediction')
    time = frame.time.to_numpy(float)
    require(np.isfinite(time).all(), 'Non-finite decision times')
    flags = np.zeros(len(frame), dtype=bool)
    for (subject, _run, _block), indices in frame.groupby(GROUPS, sort=False).indices.items():
        ix = np.asarray(indices, dtype=int)
        require(np.all(np.diff(time[ix]) > 0), 'Times must increase within each valid block')
        votes, cooldown = settings[subject]
        require(isinstance(votes, (int, np.integer)) and votes >= 1, 'Invalid persistence')
        require(np.isfinite(cooldown) and cooldown >= 0, 'Invalid cooldown')
        count, last = 0, -np.inf
        for i in ix:
            count = count + 1 if pred[i] else 0
            if count >= votes and time[i] - last >= cooldown:
                flags[i] = True
                last = time[i]
    return flags


def decision_event_ids(frame, events):
    """Match original onset-inclusive, offset-exclusive annotation intervals."""
    ids = np.full(len(frame), -1, dtype=int)
    groups = frame.groupby(['subject', 'run', 'reference_block'], sort=False).indices
    for event in events.itertuples(index=False):
        ix = np.asarray(groups.get((event.subject, event.run, event.block), []), dtype=int)
        t = frame.iloc[ix].time.to_numpy(float)
        hit = ix[(t >= event.onset) & (t < event.offset)]
        require((ids[hit] < 0).all(), 'Overlapping original event intervals')
        ids[hit] = event.event_id
    return ids


def score_condition(seed, condition, frame, flags, events, audit, event_ids):
    model, rule = CONDITIONS[condition]
    tag = dict(seed=int(seed), condition=condition, model=model, rule=rule,
               detector=model, controller=rule)
    cues = frame.loc[flags, KEYS + ['y']].copy()
    cues['event_id'] = event_ids[flags]
    for k, v in tag.items():
        cues[k] = v
    inside = cues.event_id.to_numpy() >= 0
    require(np.array_equal(inside, binary(cues.y, 'cue scoring labels')),
            'Cue labels disagree with original episode clock')
    positive_ids = cues.loc[inside, 'event_id'].to_numpy(int)
    counts = np.bincount(positive_ids, minlength=len(events))
    observed = np.bincount(event_ids[event_ids >= 0], minlength=len(events))
    first = np.full(len(events), np.inf)
    np.minimum.at(first, positive_ids, cues.loc[inside, 'time'].to_numpy(float))
    ev = events.copy()
    for k, v in tag.items():
        ev[k] = v
    ev['cue_count'] = counts
    ev['detected'] = counts > 0
    ev['observable'] = observed > 0
    ev['decision_count_inside_event'] = observed
    ev['latency_s'] = np.where(counts > 0, first - ev.onset.to_numpy(), np.nan)
    rows = []
    for subject, p in frame.groupby('subject', sort=True):
        e, c, a = ev[ev.subject == subject], cues[cues.subject == subject], audit[audit.subject == subject]
        require(len(a) > 0, f'Missing audit denominator for {subject}')
        minutes = float(a.annotated_minutes.sum())
        nonfreeze = float(a.nonfreeze_rows.sum() / 64 / 60)
        available = float(p.coverage_s.sum() / 60)
        require(0 < available <= minutes + 1e-9 and nonfreeze > 0, 'Invalid exposure')
        false, detected, within = int((c.y == 0).sum()), int(e.detected.sum()), int(e.cue_count.sum())
        repeats = within - detected
        short = e[e.duration < 2]
        rows.append(dict(**tag, subject=subject, minutes=minutes,
            nonfreeze_minutes=nonfreeze, available_minutes=available,
            decision_coverage=available / minutes, decisions=len(p),
            valid_blocks=p[GROUPS].drop_duplicates().shape[0],
            positive_decisions=int(binary(p.prediction, 'prediction').sum()),
            cues=len(c), false_cues=false, within_event_cues=within, repeated_cues=repeats,
            events_with_repeated_cues=int((e.cue_count >= 2).sum()),
            false_cues_per_minute=false / minutes,
            false_cues_per_nonfreeze_minute=false / nonfreeze,
            false_cues_per_available_minute=false / available,
            cues_per_available_minute=len(c) / available,
            repeat_cues_per_available_minute=repeats / available,
            events=len(e), events_detected=detected, events_observable=int(e.observable.sum()),
            event_sensitivity=detected / len(e) if len(e) else np.nan,
            short_events=len(short), short_events_detected=int(short.detected.sum()),
            short_event_sensitivity=float(short.detected.mean()) if len(short) else np.nan,
            median_latency_s=float(e.latency_s.median()) if detected else np.nan,
            cue_precision=within / len(c) if len(c) else np.nan))
    return pd.DataFrame(rows), ev, cues


def seed_summaries(subjects):
    rows = []
    for (seed, condition), p in subjects.groupby(['seed', 'condition'], sort=True):
        row = dict(seed=int(seed), condition=condition, model=p.model.iloc[0], rule=p.rule.iloc[0],
            detector=p.model.iloc[0], controller=p.rule.iloc[0],
            n_subjects=len(p), n_event_subjects=int((p.events > 0).sum()),
            n_short_event_subjects=int((p.short_events > 0).sum()),
            n_latency_subjects=int(p.median_latency_s.notna().sum()))
        row.update({name:float(p[name].mean()) for name in MACRO_METRICS})
        row.update({name:int(p[name].sum()) for name in COUNT_METRICS})
        row.update(available_minutes=float(p.available_minutes.sum()),
            annotated_minutes=float(p.minutes.sum()),
            pooled_decision_coverage=float(p.available_minutes.sum() / p.minutes.sum()),
            pooled_event_sensitivity=float(p.events_detected.sum() / p.events.sum()),
            pooled_false_cues_per_available_minute=float(p.false_cues.sum() / p.available_minutes.sum()),
            participants_above_2=int((p.false_cues_per_available_minute > 2).sum()),
            max_participant_false_cues_per_available_minute=float(p.false_cues_per_available_minute.max()))
        rows.append(row)
    return pd.DataFrame(rows)


def mechanics_checks():
    f = pd.DataFrame(dict(subject=['S'] * 7, run=['R'] * 7, block=['b'] * 7,
                         time=[0, .5, 1, 1.5, 2, 2.5, 3], prediction=[1, 1, 0, 1, 1, 1, 1]))
    require(f.loc[cue_flags(f, {'S':(2, 2.)}), 'time'].tolist() == [.5, 2.5],
            'Persistence/cooldown boundary check failed')
    f = pd.DataFrame(dict(subject=['S'] * 4, run=['R'] * 4, block=['a', 'a', 'b', 'b'],
                         time=[0, .5, 1, 1.5], prediction=[1, 1, 1, 1]))
    require(f.loc[cue_flags(f, {'S':(2, 8.)}), 'time'].tolist() == [.5, 1.5],
            'Block reset check failed')
    f['reference_block'] = 'ref'
    e = pd.DataFrame([dict(event_id=0, subject='S', run='R', block='ref', onset=.5, offset=1.5)])
    require(decision_event_ids(f, e).tolist() == [-1, 0, 0, -1], 'Half-open episode check failed')
    return True
