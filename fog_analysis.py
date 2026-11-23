"""Reproducible Daphnet experiment. All paths are relative to this source file."""
from pathlib import Path
import hashlib
import json
import pickle
import platform
import time
import importlib.metadata
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from fog_quality import quality_segments,PRIMARY_LIMIT_MG

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
FS, HOP, SEED = 64, 32, 2026
SENSORS = ['ankle', 'thigh', 'trunk']
AXES = ['forward', 'vertical', 'lateral']
FEATURES = ['rms', 'variance', 'log_loco', 'log_freeze', 'log_fi']

def inventory():
    """Hash every original user-supplied file; ignore OS metadata."""
    (OUT/'tables').mkdir(parents=True,exist_ok=True)
    paths = [ROOT/'README', ROOT/'Final Project Proposal.pdf']
    paths += [p for d in ['dataset','doc','scripts'] for p in (ROOT/d).rglob('*')
              if p.is_file() and p.name != '.DS_Store']
    result = pd.DataFrame([{'path':str(p.relative_to(ROOT)), 'bytes':p.stat().st_size,
                           'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)])
    result.to_csv(OUT/'tables/source_inventory.csv', index=False)
    return result

def load_data(limit_mg=PRIMARY_LIMIT_MG,write=True):
    recordings, audits, events, blocks, channels = {}, [], [], [], []
    for path in sorted((ROOT/'dataset').glob('*.txt')):
        a = np.loadtxt(path, dtype=np.int32)
        assert a.ndim == 2 and a.shape[1] == 11, path
        assert np.isfinite(a).all() and set(np.unique(a[:,-1])) <= {0,1,2}
        dt = np.diff(a[:,0]); assert (dt > 0).all(), path
        subject, run = path.stem[:3], path.stem
        recordings[run] = a
        valid = a[:,-1] != 0
        cuts = np.r_[0, np.flatnonzero((np.diff(valid.astype(int)) != 0) | (dt > 32))+1, len(a)]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if not valid[lo]: continue
            block = f'{run}_{lo}'
            blocks.append(dict(subject=subject,run=run,block=block,lo=int(lo),hi=int(hi),
                               seconds=(hi-lo)/FS))
            freezing = a[lo:hi,-1] == 2
            edges = np.diff(np.r_[False,freezing,False].astype(int))
            for s,e in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
                events.append(dict(subject=subject,run=run,block=block,
                    onset=a[lo+s,0]/1000,
                    offset=(a[lo+e,0]/1000 if lo+e < hi else a[lo+e-1,0]/1000+1/FS),
                    duration=(e-s)/FS))
        audits.append(dict(subject=subject,run=run,rows=len(a),excluded_rows=int((~valid).sum()),
            nonfreeze_rows=int((a[:,-1]==1).sum()),freeze_rows=int((a[:,-1]==2).sum()),
            annotated_minutes=valid.sum()/FS/60,freeze_minutes=(a[:,-1]==2).sum()/FS/60,
            min_dt_ms=int(dt.min()),max_dt_ms=int(dt.max()),gaps_over_32ms=int((dt>32).sum())))
        for j in range(9):
            x=a[valid,j+1]
            channels.append(dict(run=run,sensor=SENSORS[j//3],axis=AXES[j%3],
                min_mg=x.min(),max_mg=x.max(),zero_fraction=(x==0).mean(),
                constant_entire_recording=bool(np.ptp(x)==0)))
    audit, events, blocks = pd.DataFrame(audits),pd.DataFrame(events),pd.DataFrame(blocks)
    segments,flags,quality=quality_segments(recordings,blocks,limit_mg)
    audit=audit.merge(quality,on=['subject','run'],validate='one_to_one')
    if write:
        (OUT/'tables').mkdir(parents=True,exist_ok=True)
        audit.to_csv(OUT/'tables/recording_audit.csv',index=False)
        events.to_csv(OUT/'tables/annotated_events.csv',index=False)
        blocks.to_csv(OUT/'tables/annotation_blocks.csv',index=False)
        segments.to_csv(OUT/'tables/valid_blocks.csv',index=False)
        flags.to_csv(OUT/'tables/quality_flags.csv',index=False)
        quality.to_csv(OUT/'tables/quality_coverage.csv',index=False)
        pd.DataFrame(channels).to_csv(OUT/'tables/channel_audit.csv',index=False)
        (OUT/'quality_policy.json').write_text(json.dumps(dict(
            amplitude_limit_mg=limit_mg,all_zero_vector='reject if any sensor has all three axes zero',
            scope='common all-three-sensor mask for every configuration',
            replacement='none; split and reset at rejected samples',
            amplitude_rationale='heuristic artifact gate; not a verified hardware limit',
            label_use='quality decisions do not use annotations; annotations define evaluation exposure',
            event_policy='all original annotated events remain in evaluation',
            sensitivity_limit_mg=16000),indent=2))
    return recordings,audit,events,segments

def feature_vector(w, approach='combined'):
    """Trailing samples only; causal low-pass is performed before windowing."""
    if approach not in {'time','frequency','combined'}:
        raise ValueError(f'Unknown feature approach: {approach}')
    time_features=[np.sqrt((w*w).mean(axis=0)),w.var(axis=0)] if approach!='frequency' else []
    if approach=='time':
        return np.stack(time_features,axis=1).ravel()
    centered=w-w.mean(axis=0)
    p=np.abs(np.fft.rfft(centered,axis=0))**2/(FS*len(w))
    p[1:-1]*=2
    f=np.fft.rfftfreq(len(w),1/FS)
    # Disjoint bins: 3 Hz belongs to the freeze band only.
    loco=p[(f>=.5)&(f<3)].sum(axis=0)*FS/len(w)
    freeze=p[(f>=3)&(f<=8)].sum(axis=0)*FS/len(w)
    return np.stack(time_features+[
        np.log10(loco+1e-10),np.log10(freeze+1e-10),
        np.log10((freeze+1e-10)/(loco+1e-10))],axis=1).ravel()

def extract(recordings, blocks, seconds,save=True):
    n=int(seconds*FS); rows=[]; vals=[]
    sos=butter(4,20,fs=FS,output='sos')
    begin=time.perf_counter()
    for b in blocks.itertuples():
        a=recordings[b.run][b.lo:b.hi]
        x=a[:,1:10]/1000.0  # mg -> g
        zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:]
        filtered,_=sosfilt(sos,x,axis=0,zi=zi)
        # One second settling followed by a complete trailing window.
        for end in range(FS+n,len(a)+1,HOP):
            vals.append(feature_vector(filtered[end-n:end]))
            coverage=min(HOP,len(a)-(end-1))/FS
            rows.append((b.subject,b.run,b.block,a[end-1,0]/1000,int(a[end-1,-1]==2),
                         float((a[end-n:end,-1]==2).mean()),getattr(b,'reference_block',b.block),coverage))
    frame=pd.DataFrame(rows,columns=['subject','run','block','time','y','freeze_fraction','reference_block','coverage_s'])
    names=[f'{s}_{ax}_{ft}' for s in SENSORS for ax in AXES for ft in FEATURES]
    X=np.asarray(vals)
    assert np.isfinite(X).all() and len(X)==len(frame)
    frame[names]=X
    if save: frame.to_parquet(OUT/f'features_{seconds}s.parquet',index=False)
    return frame,dict(window_s=seconds,feature_extraction_ms_per_window=
        (time.perf_counter()-begin)*1000/len(frame),n_windows=len(frame))

def metrics(y,pred,prob=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    div=lambda a,b: float(a/b) if b else np.nan
    sens,spec=div(tp,tp+fn),div(tn,tn+fp)
    return dict(tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn),sensitivity=sens,specificity=spec,
        precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn),
        balanced_accuracy=float(np.nanmean([sens,spec])),
        average_precision=average_precision_score(y,prob) if prob is not None and len(np.unique(y))==2 else np.nan,
        roc_auc=roc_auc_score(y,prob) if prob is not None and len(np.unique(y))==2 else np.nan)

def macro_score(y,p,g,threshold):
    scores=[]
    for s in np.unique(g):
        ix=g==s; truth=y[ix].astype(bool); pred=p[ix]>=threshold
        rates=[]
        if truth.any(): rates.append(pred[truth].mean())
        if (~truth).any(): rates.append((~pred[~truth]).mean())
        scores.append(np.mean(rates))
    return np.mean(scores)

def estimator(family,param):
    clf=(LinearDiscriminantAnalysis(solver='lsqr',shrinkage=param) if family=='LDA' else
         LogisticRegression(C=param,class_weight='balanced',max_iter=2000,random_state=SEED))
    return make_pipeline(StandardScaler(),clf)

def feature_columns(frame, sensor_count, approach='combined'):
    if approach not in {'time','frequency','combined'}:
        raise ValueError(f'Unknown feature approach: {approach}')
    if sensor_count not in {1,2,3}:
        raise ValueError('sensor_count must be 1, 2 or 3')
    suffixes={'time':('_rms','_variance'),
              'frequency':('_log_loco','_log_freeze','_log_fi'),
              'combined':tuple('_'+f for f in FEATURES)}[approach]
    return [c for c in frame if any(c.startswith(s+'_') for s in SENSORS[:sensor_count])
            and c.endswith(suffixes)]

def nested_fit(frame, family, sensor_count, seconds, feature_approach='combined'):
    cols=feature_columns(frame,sensor_count,feature_approach)
    X=frame[cols].to_numpy(); y=frame.y.to_numpy(); groups=frame.subject.to_numpy()
    probability=np.full(len(y),np.nan); predictions=np.zeros(len(y),dtype=int)
    folds=[]
    params=['auto',.1] if family=='LDA' else [.01,.1,1.0]
    for subject in np.unique(groups):
        tr=np.flatnonzero(groups!=subject); te=np.flatnonzero(groups==subject)
        assert not set(groups[tr]) & set(groups[te])
        best=None
        for param in params:
            inner=np.full(len(tr),np.nan)
            for it,iv in GroupKFold(n_splits=3).split(X[tr],y[tr],groups[tr]):
                assert not set(groups[tr[it]]) & set(groups[tr[iv]])
                model=estimator(family,param).fit(X[tr[it]],y[tr[it]])
                inner[iv]=model.predict_proba(X[tr[iv]])[:,1]
            assert np.isfinite(inner).all()
            for threshold in np.arange(.1,.91,.05):
                score=macro_score(y[tr],inner,groups[tr],threshold)
                if best is None or score>best[0]: best=(score,param,float(threshold))
        score,param,threshold=best
        fit_start=time.perf_counter()
        model=estimator(family,param).fit(X[tr],y[tr])
        fit_ms=(time.perf_counter()-fit_start)*1000
        start=time.perf_counter(); prob=model.predict_proba(X[te])[:,1]
        batch_ms=(time.perf_counter()-start)*1000/len(te)
        # Per-decision library overhead; excludes feature extraction and filtering.
        start=time.perf_counter()
        for i in te[:100]: model.predict_proba(X[i:i+1])
        single_ms=(time.perf_counter()-start)*1000/min(len(te),100)
        probability[te]=prob; predictions[te]=prob>=threshold
        folds.append(dict(subject=subject,model=family,window_s=seconds,sensors=sensor_count,
            parameter=str(param),threshold=threshold,inner_macro_balanced_accuracy=score,
            batch_predict_ms_per_window=batch_ms,single_predict_ms=single_ms,
            serialized_model_bytes=len(pickle.dumps(model)),features=len(cols),
            feature_approach=feature_approach,final_fit_ms=fit_ms,
            signal_buffer_bytes=seconds*FS*sensor_count*3*8))
    meta=['subject','run','block','time','y','freeze_fraction']
    meta += [c for c in ['reference_block','coverage_s'] if c in frame]
    result=frame[meta].copy()
    result['probability']=probability; result['prediction']=predictions
    result['model']=family; result['window_s']=seconds; result['sensors']=sensor_count
    return result,pd.DataFrame(folds)

def matlab_baseline(recordings, blocks):
    """Exact FFT indexing and energy convention from supplied x_fi.m (4 s)."""
    rows=[]
    for b in blocks.itertuples():
        a=recordings[b.run][b.lo:b.hi]
        # MATLAB jPos=257 uses samples 2:257; reset at valid-block boundary.
        for end in range(257,len(a)+1,HOP):
            w=a[end-256:end,2].astype(float); w-=w.mean()
            p=np.abs(np.fft.fft(w))**2/256
            # MATLAB bins 2:12 and 12:32 map to Python 1:12 and 11:32.
            loco=np.trapezoid(p[1:12],dx=1/FS)
            freeze=np.trapezoid(p[11:32],dx=1/FS)
            fi=freeze/max(loco,1e-10)
            pred=int(fi>3 and loco+freeze>=2**12)
            rows.append(dict(subject=b.subject,run=b.run,block=b.block,time=a[end-1,0]/1000,
                y=int(a[end-1,-1]==2),freeze_fraction=(a[end-256:end,-1]==2).mean(),
                probability=fi,prediction=pred,model='FI-fixed',window_s=4,sensors=1))
            rows[-1]['reference_block']=getattr(b,'reference_block',b.block)
            rows[-1]['coverage_s']=min(HOP,len(a)-(end-1))/FS
    return pd.DataFrame(rows)

def cues_for(pred, persistence=2, cooldown_s=2.0):
    """Causal persistence/cooldown controller; defaults define the frozen benchmark."""
    if not isinstance(persistence,(int,np.integer)) or persistence<1 or cooldown_s<0:
        raise ValueError('Persistence must be a positive integer and cooldown must be nonnegative.')
    rows=[]
    for block, d in pred.groupby('block',sort=False):
        count=0; last=-np.inf
        for r in d.sort_values('time').itertuples():
            count=count+1 if r.prediction else 0
            if count>=persistence and r.time-last>=cooldown_s:
                rows.append(dict(subject=r.subject,run=r.run,block=block,time=r.time,y=r.y,
                                 reference_block=getattr(r,'reference_block',block)))
                last=r.time
    return pd.DataFrame(rows,columns=['subject','run','block','time','y','reference_block'])

def evaluate(pred,events,audit):
    subject_rows=[]; event_rows=[]; cue_rows=[]
    for key,d in pred.groupby(['model','window_s','sensors'],sort=False):
        tag=dict(zip(['model','window_s','sensors'],key))
        cues=cues_for(d)
        for c in cues.to_dict('records'): cue_rows.append({**tag,**c})
        for e in events.to_dict('records'):
            hit=cues[(cues.reference_block==e['block']) & (cues.time>=e['onset']) & (cues.time<e['offset'])]
            ref=d.reference_block if 'reference_block' in d else d.block
            observable=d[(ref==e['block']) & (d.time>=e['onset']) & (d.time<e['offset'])]
            event_rows.append({**tag,**e,'detected':not hit.empty,'observable':not observable.empty,
                'latency_s':hit.time.min()-e['onset'] if not hit.empty else np.nan})
        ev=pd.DataFrame(event_rows[-len(events):])
        for subject,s in d.groupby('subject'):
            cm=metrics(s.y,s.prediction,s.probability)
            # FI is a score, not a probability; rank metrics remain valid.
            es=ev[ev.subject==subject]; cs=cues[cues.subject==subject]
            minutes=audit.loc[audit.subject==subject,'annotated_minutes'].sum()
            nonfreeze=audit.loc[audit.subject==subject,'nonfreeze_rows'].sum()/FS/60
            available=s.coverage_s.sum()/60 if 'coverage_s' in s else minutes
            false=int((cs.y==0).sum()); hits=int(es.detected.sum())
            subject_rows.append({**tag,'subject':subject,**cm,'minutes':minutes,
                'nonfreeze_minutes':nonfreeze,'false_cues':false,'cues':len(cs),
                'false_cues_per_minute':false/minutes,'false_cues_per_nonfreeze_minute':false/nonfreeze,
                'available_minutes':available,'decision_coverage':available/minutes,
                'false_cues_per_available_minute':false/available if available else np.nan,
                'events':len(es),'events_detected':hits,'events_observable':int(es.observable.sum()),
                'event_sensitivity':hits/len(es) if len(es) else np.nan,
                'median_latency_s':es.latency_s.median() if hits else np.nan,
                'cue_precision':float(cs.y.mean()) if len(cs) else np.nan})
    return pd.DataFrame(subject_rows),pd.DataFrame(event_rows),pd.DataFrame(cue_rows)

def summarize(subjects, n_boot=2000):
    rng=np.random.default_rng(SEED); rows=[]
    fields=['sensitivity','specificity','precision','f1','balanced_accuracy','average_precision',
            'roc_auc','event_sensitivity','false_cues_per_minute','cue_precision','median_latency_s',
            'false_cues_per_available_minute','decision_coverage']
    for key,d in subjects.groupby(['model','window_s','sensors'],sort=False):
        row=dict(zip(['model','window_s','sensors'],key))
        ix=rng.integers(0,len(d),(n_boot,len(d)))
        for metric in fields:
            v=d[metric].to_numpy(float); good=np.isfinite(v)
            row[metric]=float(v[good].mean()) if good.any() else np.nan
            sampled=v[ix]; counts=np.isfinite(sampled).sum(axis=1)
            means=np.nansum(sampled,axis=1)/np.maximum(counts,1)
            means=means[counts>0]
            row[metric+'_lo'],row[metric+'_hi']=np.quantile(means,[.025,.975]) if len(means) else [np.nan,np.nan]
        row['pooled_event_sensitivity']=d.events_detected.sum()/d.events.sum()
        row['pooled_false_cues_per_minute']=d.false_cues.sum()/d.minutes.sum()
        row['pooled_false_cues_per_available_minute']=d.false_cues.sum()/d.available_minutes.sum()
        row['pooled_decision_coverage']=d.available_minutes.sum()/d.minutes.sum()
        row['n_subjects']=len(d)
        rows.append(row)
    return pd.DataFrame(rows)

def run_experiment():
    OUT.mkdir(exist_ok=True); (OUT/'tables').mkdir(exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    inventory(); recordings,audit,events,blocks=load_data()
    predictions=[]; folds=[]; costs=[]
    with threadpool_limits(limits=1):
        for seconds in [2,4,6]:
            print(f'Extracting {seconds}s features',flush=True)
            frame,cost=extract(recordings,blocks,seconds); costs.append(cost)
            for count in [1,2,3]:
                for family in ['LDA','LR']:
                    print(f'Nested LOSO: {seconds}s, {count} sensors, {family}',flush=True)
                    p,f=nested_fit(frame,family,count,seconds); predictions.append(p); folds.append(f)
    predictions.append(matlab_baseline(recordings,blocks))
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_parquet(OUT/'out_of_subject_predictions.parquet',index=False)
    pd.concat(folds).to_csv(OUT/'tables/fold_parameters_and_costs.csv',index=False)
    pd.DataFrame(costs).to_csv(OUT/'tables/feature_costs.csv',index=False)
    subjects,ev,cues=evaluate(pred,events,audit)
    for name,df in [('subject_metrics',subjects),('event_results',ev),('cue_log',cues),('summary',summarize(subjects))]:
        df.to_csv(OUT/f'tables/{name}.csv',index=False)
    env=dict(python=platform.python_version(),platform=platform.platform(),seed=SEED,
        packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','matplotlib','nbformat','nbclient','ipywidgets','reportlab','jupyterlab','pyarrow']})
    (OUT/'environment.json').write_text(json.dumps(env,indent=2))
    print('Experiment complete.',flush=True)
    return recordings,audit,events,blocks,pred,subjects,ev,cues

if __name__=='__main__':
    run_experiment()
