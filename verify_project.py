"""Checks for saved feature comparisons, participant isolation and original sources."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fog_analysis import OUT,ROOT
from verify_analysis import verify

def verify_project():
    verify()
    s=pd.read_csv(OUT/'tables/feature_approach_summary.csv')
    f=pd.read_csv(OUT/'tables/feature_approach_folds.csv')
    p=pd.read_parquet(OUT/'feature_approach_predictions.parquet')
    assert len(s)==6 and len(f)==60
    assert s.groupby(['decoder','feature_approach']).size().eq(1).all()
    assert f.groupby(['decoder','feature_approach']).subject.nunique().eq(10).all()
    assert p.groupby('model').subject.nunique().eq(10).all()
    for approach,n in [('time',18),('frequency',27),('combined',45)]:
        assert f.loc[f.feature_approach==approach,'features'].eq(n).all()
    for subject,d in p.groupby('subject'):
        reference=None
        for model,rows in d.groupby('model'):
            keys=rows[['run','block','time','y']].sort_values(['run','block','time']).reset_index(drop=True)
            if reference is None: reference=keys
            else: pd.testing.assert_frame_equal(reference,keys)
    base=pd.read_parquet(OUT/'out_of_subject_predictions.parquet')
    for model in ['LDA','LR']:
        expected=base[(base.model==model)&(base.window_s==4)&(base.sensors==3)]
        actual=p[p.model==model+'-combined']
        assert np.array_equal(expected.prediction.to_numpy(),actual.prediction.to_numpy())
        assert np.array_equal(expected.probability.to_numpy(),actual.probability.to_numpy())
    cost=pd.read_csv(OUT/'tables/feature_approach_costs.csv')
    assert cost.windows_per_repeat.eq(500).all() and cost.feature_ms_per_window.gt(0).all()
    from sklearn.metrics import roc_auc_score
    primary_summary=pd.read_csv(OUT/'tables/summary.csv')
    for family in ['LDA','LR']:
        d=base[(base.model==family)&(base.window_s==4)&(base.sensors==3)]
        eligible={subject:roc_auc_score(g.y,g.probability) for subject,g in d.groupby('subject') if g.y.nunique()==2}
        assert len(eligible)==8 and not {'S04','S10'}.intersection(eligible)
        expected=primary_summary.query('model == @family and window_s == 4 and sensors == 3').iloc[0]
        assert np.isclose(np.mean(list(eligible.values())),expected.roc_auc,atol=1e-12)
    sensor=pd.read_csv(OUT/'tables/sensor_subset_metrics.csv')
    assert len(sensor)==6 and set(sensor.sensors)=={1,2,3}
    for r in sensor.itertuples():
        expected=primary_summary.query('model == @r.model and window_s == 4 and sensors == @r.sensors').iloc[0]
        assert np.isclose(r.roc_auc,expected.roc_auc)
    curves=pd.read_csv(OUT/'tables/classifier_roc_curves.csv')
    assert curves.eligible_participants.eq(8).all()
    assert curves.mean_sensitivity.between(0,1).all()
    for family,d in curves.groupby('decoder'):
        assert len(d)==501 and np.all(np.diff(d.mean_sensitivity)>=-1e-12)
    inv=pd.read_csv(OUT/'tables/source_inventory.csv')
    for row in inv.itertuples():
        assert hashlib.sha256((ROOT/row.path).read_bytes()).hexdigest()==row.sha256
    print('Passed: six feature/decoder settings, 60 outer fits, identical sample grids, reused combined fits, separate costs, ROC curves, sensor subsets, and unchanged original files.')

if __name__=='__main__': verify_project()
