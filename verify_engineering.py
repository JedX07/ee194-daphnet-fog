"""Checks for causal controller equivalence, outer-fold isolation and stress accounting."""
import json
import numpy as np
import pandas as pd
from engineering_analysis import CueContext,TARGET_FALSE_CUES
from fog_analysis import OUT,cues_for

def verify_engineering():
    frame=pd.read_parquet(OUT/'features_4s.parquet')
    events=pd.read_csv(OUT/'tables/annotated_events.csv')
    sample=frame[frame.subject=='S01'].reset_index(drop=True)
    rng=np.random.default_rng(2026);prob=rng.uniform(size=len(sample))
    context=CueContext(sample,events[events.subject=='S01'])
    for threshold,votes,cooldown in [(.5,2,2.),(.3,1,8.),(.8,3,4.),(1.01,1,2.)]:
        p=sample.copy();p['prediction']=(prob>=threshold).astype(int)
        expected=cues_for(p,persistence=votes,cooldown_s=cooldown)
        ix=context.cue_indices(prob,threshold,votes,cooldown)
        np.testing.assert_array_equal(sample.iloc[ix].time.to_numpy(),expected.time.to_numpy())
        np.testing.assert_array_equal(sample.iloc[ix].block.to_numpy(),expected.block.to_numpy())
    negative=CueContext(frame[frame.subject=='S04'],events[events.subject=='S04'])
    assert negative.event_counts.sum()==0
    folds=pd.read_csv(OUT/'tables/engineering_fold_parameters.csv')
    grid=pd.read_csv(OUT/'tables/engineering_inner_grid.csv')
    for f in folds.itertuples():
        train=json.loads(f.training_subjects);assert len(train)==9 and f.subject not in train
        for split in json.loads(f.inner_splits):
            assert not set(split['training'])&set(split['validation'])
            assert f.subject not in split['training']+split['validation']
            assert set(split['training']+split['validation'])==set(train)
        feasible=grid[(grid.subject==f.subject)&grid.feasible]
        assert len(feasible)>0
        assert f.inner_false_cues_per_available_minute<=TARGET_FALSE_CUES+1e-10
        best=feasible.sort_values(['inner_event_sensitivity','inner_false_cues_per_available_minute'],ascending=[False,True]).iloc[0]
        np.testing.assert_allclose(f.inner_event_sensitivity,best.inner_event_sensitivity)
        np.testing.assert_allclose(f.inner_false_cues_per_available_minute,best.inner_false_cues_per_available_minute)
    pred=pd.read_parquet(OUT/'engineering_predictions.parquet')
    assert pred.groupby(['condition','model']).subject.nunique().eq(10).all()
    metrics=pd.read_csv(OUT/'tables/engineering_subject_metrics.csv')
    assert metrics.groupby(['condition','model']).events.sum().eq(237).all()
    ev=pd.read_csv(OUT/'tables/engineering_events.csv');assert len(ev)==8*237
    assert not (ev.detected&~ev.observable).any()
    old=pd.read_csv(OUT/'tables/feature_approach_subject_metrics.csv')
    old=old[old.model=='LDA-frequency'].sort_values('subject')
    new=metrics[(metrics.condition=='original')&(metrics.model=='LDA-frequency')].sort_values('subject')
    for field in ['balanced_accuracy','events_detected','false_cues','available_minutes','median_latency_s']:
        np.testing.assert_allclose(old[field],new[field],equal_nan=True)
    s=pd.read_csv(OUT/'tables/engineering_summary.csv')
    assert s[s.condition=='trunk_dropout_20pct'].pooled_decision_coverage.max()<s[s.condition=='original'].pooled_decision_coverage.min()
    for _,d in pred.groupby(['condition','model','block']):
        times=d.loc[d.cue,'time'].to_numpy();subject=d.subject.iloc[0]
        cooldown=2 if d.model.iloc[0]=='LDA-frequency' else float(folds.set_index('subject').loc[subject,'cooldown_s'])
        assert (np.diff(times)>=cooldown-1e-9).all()
    print('Passed controller equivalence, negative-only handling, training/test isolation, inner optimum, reference reproduction, all-event scoring, dropout coverage and causal cooldown checks.')

if __name__=='__main__':verify_engineering()
