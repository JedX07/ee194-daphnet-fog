"""Verify spectral sensitivity isolation, known signals and unchanged reference fits."""
import json
import numpy as np
import pandas as pd
from fog_analysis import OUT, FS
from spectral_analysis import welch_features


def verify_spectral():
    # Known, equal-energy signals distinguish frequency while preserving PSD units.
    t=np.arange(4*FS)/FS
    powers=[];ratios=[]
    for frequency in [1,5]:
        x=np.tile(np.sin(2*np.pi*frequency*t)[:,None],(1,9))
        values,f,p=welch_features(x)
        powers.append(p.sum(axis=0)*(f[1]-f[0]))
        ratios.append(values.reshape(9,3)[:,2])
        np.testing.assert_allclose(values.reshape(9,3)[:,2],
            values.reshape(9,3)[:,1]-values.reshape(9,3)[:,0],atol=1e-12)
    np.testing.assert_allclose(powers,.5,atol=1e-12)
    assert np.all(ratios[0]<-8) and np.all(ratios[1]>8)
    design=json.loads((OUT/'spectral_design.json').read_text())
    assert design['observed_training_rank']==18
    redundancy=pd.read_csv(OUT/'tables/spectral_redundancy.csv')
    assert redundancy.maximum_absolute_identity_error.max()<1e-12
    folds=pd.read_csv(OUT/'tables/spectral_fold_parameters.csv')
    assert len(folds)==60
    assert folds.groupby(['variant','decoder']).subject.nunique().eq(10).all()
    for variant,n in [('rectangular',27),('nonredundant',18),('welch',27)]:
        assert folds.loc[folds.variant==variant,'features'].eq(n).all()
    predictions=pd.read_parquet(OUT/'spectral_predictions.parquet')
    original=pd.read_parquet(OUT/'feature_approach_predictions.parquet')
    reference=None
    keys=['subject','run','block','time','y']
    for model,d in predictions.groupby('model'):
        grid=d[keys].reset_index(drop=True)
        if reference is None:reference=grid
        else:pd.testing.assert_frame_equal(reference,grid)
    for family in ['LDA','LR']:
        a=predictions[predictions.model==family+'-rectangular'].reset_index(drop=True)
        b=original[original.model==family+'-frequency'].reset_index(drop=True)
        for col in keys+['prediction','probability']:
            pd.testing.assert_series_equal(a[col],b[col])
        source=pd.read_csv(OUT/'tables/feature_approach_folds.csv')
        source=source[(source.decoder==family)&(source.feature_approach=='frequency')]
        actual=folds[(folds.decoder==family)&(folds.variant=='rectangular')]
        for col in ['subject','parameter','threshold']:
            # CSV inference differs when the combined table contains no 'auto' fits.
            pd.testing.assert_series_equal(actual[col].astype(str).reset_index(drop=True),source[col].astype(str).reset_index(drop=True))
    events=pd.read_csv(OUT/'tables/spectral_events.csv')
    assert events.groupby('model').size().eq(237).all()
    checks=json.loads((OUT/'signal_validation.json').read_text())
    assert max(checks['stream_chunk_max_absolute_errors'].values())<1e-12
    assert checks['prefix_rows_verified']>=12
    assert checks['sampling_clock_max_error_ms']<1
    assert checks['first_4s_decision_after_segment_start_s']==319/64
    print('Passed: known-signal Welch units/band separation, rank-18 identity, 60 participant folds, identical grids, unchanged original spectral predictions, 237 events per variant and streaming timing checks.')

if __name__=='__main__':verify_spectral()
