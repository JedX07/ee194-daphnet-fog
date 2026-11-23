"""Compare time-domain, frequency-domain and combined accelerometer features."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
from threadpoolctl import threadpool_limits
from fog_analysis import (ROOT,OUT,FS,SEED,nested_fit,evaluate,summarize,feature_vector,
                          feature_columns)

def run_feature_analysis(force=False):
    paths=[ROOT/'fog_analysis.py',ROOT/'fog_quality.py',Path(__file__),OUT/'features_4s.parquet',
           OUT/'out_of_subject_predictions.parquet',OUT/'tables/annotated_events.csv']
    signature={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    marker=OUT/'feature_analysis_signature.json'
    if not force and marker.exists() and json.loads(marker.read_text())==signature:
        return pd.read_csv(OUT/'tables/feature_approach_summary.csv')
    frame=pd.read_parquet(OUT/'features_4s.parquet')
    pred=[]; folds=[]
    with threadpool_limits(limits=1):
        for approach in ['time','frequency']:
            for family in ['LDA','LR']:
                print(f'Feature comparison: {approach}, {family}, 4 s / 3 sensors',flush=True)
                p,f=nested_fit(frame,family,3,4,feature_approach=approach)
                p['model']=family+'-'+approach
                f['decoder']=family
                pred.append(p);folds.append(f)
    # Reuse the identical prior combined-feature fits; do not retrain them to choose a winner.
    original=pd.read_parquet(OUT/'out_of_subject_predictions.parquet')
    combined=original[(original.window_s==4)&(original.sensors==3)&original.model.isin(['LDA','LR'])].copy()
    combined['model']=combined.model+'-combined'; pred.append(combined)
    oldfold=pd.read_csv(OUT/'tables/fold_parameters_and_costs.csv')
    oldfold=oldfold[(oldfold.window_s==4)&(oldfold.sensors==3)].copy()
    oldfold['feature_approach']='combined'; oldfold['decoder']=oldfold.model
    folds.append(oldfold)
    predictions=pd.concat(pred,ignore_index=True)
    predictions.to_parquet(OUT/'feature_approach_predictions.parquet',index=False)
    pd.concat(folds).to_csv(OUT/'tables/feature_approach_folds.csv',index=False)
    events=pd.read_csv(OUT/'tables/annotated_events.csv')
    audit=pd.read_csv(OUT/'tables/recording_audit.csv')
    subject,ev,cues=evaluate(predictions,events,audit)
    summary=summarize(subject)
    for name,d in [('summary',summary),('subject_metrics',subject),('events',ev),('cues',cues)]:
        d[['decoder','feature_approach']]=d.model.str.split('-',n=1,expand=True)
        d.to_csv(OUT/f'tables/feature_approach_{name}.csv',index=False)
    # Paired comparisons share participants, window timing, sensors and cue policy.
    rng=np.random.default_rng(SEED); comparisons=[]
    for family in ['LDA','LR']:
        d=subject[subject.decoder==family]
        for metric in ['balanced_accuracy','sensitivity','precision','event_sensitivity','false_cues_per_available_minute']:
            tab=d.pivot(index='subject',columns='feature_approach',values=metric)
            for a,b in [('frequency','time'),('combined','time'),('combined','frequency')]:
                vals=(tab[a]-tab[b]).dropna().to_numpy()
                boot=vals[rng.integers(0,len(vals),(2000,len(vals)))].mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                comparisons.append(dict(decoder=family,comparison=f'{a} minus {b}',metric=metric,
                    difference=vals.mean(),lo=lo,hi=hi,participants=len(vals)))
    pd.DataFrame(comparisons).to_csv(OUT/'tables/feature_approach_paired.csv',index=False)
    benchmark_features()
    marker.write_text(json.dumps(signature,indent=2))
    return summary

def benchmark_features():
    a=np.loadtxt(ROOT/'dataset/S01R01.txt',dtype=np.int32)
    # First valid block; causal filtering matches the original feature pipeline.
    blocks=pd.read_csv(OUT/'tables/valid_blocks.csv')
    b=blocks[blocks.run=='S01R01'].iloc[0]
    x=a[int(b.lo):int(b.hi),1:10]/1000.
    sos=butter(4,20,fs=FS,output='sos'); zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:]
    filt,_=sosfilt(sos,x,axis=0,zi=zi)
    windows=[filt[e-256:e] for e in range(FS+256,min(len(filt),FS+256+32*500),32)]
    # Independent verification: domain-only vectors exactly match their combined columns.
    full=feature_vector(windows[0]).reshape(9,5)
    assert np.allclose(full[:,:2].ravel(),feature_vector(windows[0],'time'))
    assert np.allclose(full[:,2:].ravel(),feature_vector(windows[0],'frequency'))
    rows=[]
    with threadpool_limits(limits=1):
        for approach in ['time','frequency','combined']:
            elapsed=[]
            for repeat in range(3):
                start=time.perf_counter()
                for w in windows: v=feature_vector(w,approach)
                elapsed.append((time.perf_counter()-start)*1000/len(windows))
            rows.append(dict(feature_approach=approach,features=len(v),
                feature_ms_per_window=float(np.median(elapsed)),
                repeats=3,windows_per_repeat=len(windows),signal_buffer_bytes=256*9*8,
                feature_vector_bytes=v.nbytes,
                feature_complexity='O(CN)' if approach=='time' else 'O(CN log N)'))
    pd.DataFrame(rows).to_csv(OUT/'tables/feature_approach_costs.csv',index=False)

if __name__=='__main__': run_feature_analysis()
