"""Proposal-consistent spectral-estimator and exact-redundancy sensitivity tests.

Inspired by supplied Labs 2/4/6; no EEG bands, lab tasks, or new decoder families
are imported. Primary models/controller remain unchanged. All variants are
exploratory after prior results inspection and use the existing nested LOSO code.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from scipy.signal import welch,butter,sosfilt,sosfilt_zi
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
import fog_analysis as fa

VARIANTS=['rectangular','nonredundant','welch']

def welch_features(w):
    f,p=welch(w,fs=fa.FS,window='hann',nperseg=128,noverlap=64,
        nfft=128,detrend='constant',scaling='density',axis=0,average='mean')
    df=f[1]-f[0]
    loco=p[(f>=.5)&(f<3)].sum(axis=0)*df
    freeze=p[(f>=3)&(f<=8)].sum(axis=0)*df
    values=np.stack([np.log10(loco+1e-10),np.log10(freeze+1e-10),
        np.log10((freeze+1e-10)/(loco+1e-10))],axis=1).ravel()
    return values,f,p


def extract_welch(frame):
    recordings,audit,events,blocks=fa.load_data(write=False)
    values=[];keys=[];sums={};counts={};start=time.perf_counter()
    sos=butter(4,20,fs=fa.FS,output='sos')
    for b in blocks.itertuples():
        a=recordings[b.run][b.lo:b.hi];x=a[:,1:10]/1000.
        filtered,_=sosfilt(sos,x,axis=0,zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:])
        for end in range(fa.FS+256,len(a)+1,fa.HOP):
            v,f,p=welch_features(filtered[end-256:end]);values.append(v)
            keys.append((b.block,a[end-1,0]/1000))
            labels=a[end-256:end,-1]
            if b.subject!='S01' and (np.all(labels==1) or np.all(labels==2)):
                key=(b.subject,int(labels[-1]==2))
                if key not in sums:sums[key]=np.zeros(len(f));counts[key]=0
                sums[key]+=p[:,1];counts[key]+=1  # ankle vertical
    assert keys==list(zip(frame.block,frame.time)), 'Spectral variants must use identical decision grids'
    result=frame.copy();cols=fa.feature_columns(result,3,'frequency');result[cols]=np.asarray(values)
    shared=sorted({s for s,y in sums if (s,0) in sums and (s,1) in sums})
    psd=[]
    for subject in shared:
        for label in [0,1]:
            power=sums[(subject,label)]/counts[(subject,label)]
            psd.extend(dict(subject=subject,y=label,frequency_hz=float(fr),psd_g2_per_hz=float(v),
                windows=counts[(subject,label)]) for fr,v in zip(f,power))
    pd.DataFrame(psd).to_csv(fa.OUT/'tables/training_welch_psd.csv',index=False)
    return result,dict(estimator='welch',windows=len(values),
        extraction_ms_per_window=(time.perf_counter()-start)*1000/len(values))


def run_spectral_analysis(force=False):
    paths=[Path(__file__),fa.ROOT/'fog_analysis.py',fa.ROOT/'fog_quality.py',
        fa.OUT/'features_4s.parquet',fa.OUT/'feature_approach_predictions.parquet']
    signature={str(p.relative_to(fa.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    marker=fa.OUT/'spectral_signature.json'
    if not force and marker.exists() and json.loads(marker.read_text())==signature:
        return pd.read_csv(fa.OUT/'tables/spectral_summary.csv')
    frame=pd.read_parquet(fa.OUT/'features_4s.parquet')
    train=frame[frame.subject!='S01'];audit_rows=[]
    for sensor in fa.SENSORS:
        for axis in fa.AXES:
            stem=f'{sensor}_{axis}'
            error=train[stem+'_log_fi']-(train[stem+'_log_freeze']-train[stem+'_log_loco'])
            audit_rows.append(dict(sensor=sensor,axis=axis,training_subjects='S02–S10',
                maximum_absolute_identity_error=float(np.max(np.abs(error)))))
    cols=fa.feature_columns(train,3,'frequency')
    rank=np.linalg.matrix_rank(StandardScaler().fit_transform(train[cols]))
    pd.DataFrame(audit_rows).to_csv(fa.OUT/'tables/spectral_redundancy.csv',index=False)
    (fa.OUT/'spectral_design.json').write_text(json.dumps(dict(original_features=27,
        observed_training_rank=int(rank),nonredundant_features=18,
        retained_per_axis=['log_loco','log_fi'],dropped_per_axis=['log_freeze'],
        identity='log_fi = log_freeze - log_loco (same epsilon floors)',
        welch=dict(trailing_window_s=4,subsegment_s=2,window='periodic Hann',overlap=.5,
            subsegments=3,bin_spacing_hz=.5),
        original=dict(trailing_window_s=4,window='rectangular',bin_spacing_hz=.25),
        status='Exploratory sensitivity only; original primary and cue-aware operating points remain unchanged.'),indent=2))
    reduced=frame.drop(columns=[c for c in frame if c.endswith('_log_freeze')])
    welch_frame,cost=extract_welch(frame)
    pd.DataFrame([cost]).to_csv(fa.OUT/'tables/welch_cost.csv',index=False)
    predictions=[];folds=[]
    original=pd.read_parquet(fa.OUT/'feature_approach_predictions.parquet')
    base=original[original.model.isin(['LDA-frequency','LR-frequency'])].copy()
    base['model']=base.model.str.replace('-frequency','-rectangular',regex=False);predictions.append(base)
    oldfold=pd.read_csv(fa.OUT/'tables/feature_approach_folds.csv')
    oldfold=oldfold[oldfold.feature_approach=='frequency'].copy();oldfold['variant']='rectangular';folds.append(oldfold)
    with threadpool_limits(limits=1):
        for variant,features in [('nonredundant',reduced),('welch',welch_frame)]:
            for family in ['LDA','LR']:
                print('Spectral sensitivity:',variant,family,flush=True)
                p,f=fa.nested_fit(features,family,3,4,feature_approach='frequency')
                p['model']=family+'-'+variant;f['variant']=variant
                predictions.append(p);folds.append(f)
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_parquet(fa.OUT/'spectral_predictions.parquet',index=False)
    pd.concat(folds).to_csv(fa.OUT/'tables/spectral_fold_parameters.csv',index=False)
    audit=pd.read_csv(fa.OUT/'tables/recording_audit.csv');events=pd.read_csv(fa.OUT/'tables/annotated_events.csv')
    subjects,ev,cues=fa.evaluate(pred,events,audit);summary=fa.summarize(subjects)
    for name,d in [('summary',summary),('subject_metrics',subjects),('events',ev),('cues',cues)]:
        d[['decoder','variant']]=d.model.str.split('-',n=1,expand=True)
        d.to_csv(fa.OUT/f'tables/spectral_{name}.csv',index=False)
    rng=np.random.default_rng(fa.SEED);paired=[]
    for family in ['LDA','LR']:
        d=subjects[subjects.decoder==family]
        for metric in ['balanced_accuracy','event_sensitivity','false_cues_per_available_minute']:
            t=d.pivot(index='subject',columns='variant',values=metric)
            for variant in ['nonredundant','welch']:
                delta=(t[variant]-t.rectangular).dropna().to_numpy()
                boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                paired.append(dict(decoder=family,variant=variant,metric=metric,difference=delta.mean(),
                    lo=lo,hi=hi,participants=len(delta)))
    pd.DataFrame(paired).to_csv(fa.OUT/'tables/spectral_paired.csv',index=False)
    marker.write_text(json.dumps(signature,indent=2))
    return summary

if __name__=='__main__':run_spectral_analysis()
