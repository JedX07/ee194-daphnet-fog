"""Nested cue-aware selection and frozen-model full-pipeline sensor stress tests.

Exploratory extension: architecture chosen after prior results were inspected.
Outer test labels never choose a fold's model or controller. The 2/min target is
an engineering illustration, not a clinically endorsed operating requirement.
"""
from pathlib import Path
import hashlib,json,pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import fog_analysis as fa
from fog_quality import quality_segments

TARGET_FALSE_CUES=2.0
THRESHOLDS=[.2,.3,.4,.5,.6,.7,.8,.9,1.01]
VOTES=[1,2,3]
COOLDOWNS=[2.,4.,8.]
CONDITIONS=['original','rotation_30deg','gain_110pct','trunk_dropout_20pct']

class CueContext:
    """Precomputed timing/reference metadata for efficient inner-grid scoring."""
    def __init__(self,frame,events):
        self.frame=frame.reset_index(drop=True)
        self.subjects=sorted(self.frame.subject.unique())
        self.lookup={s:i for i,s in enumerate(self.subjects)}
        self.subject_id=self.frame.subject.map(self.lookup).to_numpy(dtype=int)
        self.time=self.frame.time.to_numpy()
        self.y=self.frame.y.to_numpy().astype(bool)
        self.groups=[np.asarray(ix,dtype=int) for ix in self.frame.groupby('block',sort=False).indices.values()]
        self.events=events[events.subject.isin(self.subjects)].reset_index(drop=True)
        self.event_subject=self.events.subject.map(self.lookup).to_numpy(dtype=int)
        self.event_counts=np.bincount(self.event_subject,minlength=len(self.subjects))
        self.minutes=np.bincount(self.subject_id,weights=self.frame.coverage_s,minlength=len(self.subjects))/60
        self.event_code=np.full(len(frame),-1,dtype=int)
        for parent,ix in self.frame.groupby('reference_block',sort=False).indices.items():
            ix=np.asarray(ix);t=self.time[ix]
            for event_id,e in self.events[self.events.block==parent].iterrows():
                self.event_code[ix[(t>=e.onset)&(t<e.offset)]]=event_id
        assert np.array_equal(self.event_code>=0,self.y), 'Timestamp/reference-event mapping mismatch'

    def cue_indices(self,probability,threshold,votes,cooldown):
        prob=np.asarray(probability);cues=[]
        for ix in self.groups:
            positive=prob[ix]>=threshold
            step=np.arange(len(ix))
            last_negative=np.maximum.accumulate(np.where(~positive,step,-1))
            candidates=ix[(step-last_negative)>=votes]
            last=-np.inf
            for j in candidates:
                if self.time[j]-last>=cooldown:
                    cues.append(j);last=self.time[j]
        return np.asarray(cues,dtype=int)

    def score(self,probability,threshold,votes,cooldown):
        ix=self.cue_indices(probability,threshold,votes,cooldown)
        false=np.bincount(self.subject_id[ix[~self.y[ix]]],minlength=len(self.subjects))
        hits=np.unique(self.event_code[ix]);hits=hits[hits>=0]
        detected=np.bincount(self.event_subject[hits],minlength=len(self.subjects))
        present=self.event_counts>0
        sensitivity=float(np.mean(detected[present]/self.event_counts[present]))
        burden=float(np.mean(false/self.minutes))
        return sensitivity,burden,ix


def sensor_conditions(recordings,annotation_blocks):
    """Perturb held-out inputs; rerun QC and extraction, without model retraining."""
    result={}
    theta=np.deg2rad(30)
    rotation=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
    for condition in CONDITIONS[1:]:
        altered={}
        for run,a in recordings.items():
            b=a.copy()
            if condition=='rotation_30deg':
                sensor=b[:,1:10].reshape(-1,3,3).astype(float)
                b[:,1:10]=np.rint(sensor@rotation.T).reshape(-1,9).astype(np.int32)
            elif condition=='gain_110pct':
                b[:,1:10]=np.rint(b[:,1:10]*1.1).astype(np.int32)
            else:
                valid=np.flatnonzero(b[:,-1]!=0)
                # A defined contiguous fault in the last 20% of experiment samples.
                b[valid[int(.8*len(valid)):],7:10]=0
            altered[run]=b
        segments,flags,coverage=quality_segments(altered,annotation_blocks)
        frame,_=fa.extract(altered,segments,4,save=False)
        result[condition]=frame
        coverage.to_csv(fa.OUT/f'tables/stress_{condition}_coverage.csv',index=False)
        print('Constructed stress condition:',condition,len(frame),'decisions',flush=True)
    return result


def evaluate_actions(predictions,events,audit):
    subjects=[];event_rows=[];cue_rows=[]
    for (condition,model),d in predictions.groupby(['condition','model'],sort=False):
        tag=dict(condition=condition,model=model,window_s=4,sensors=3)
        cues=d[d.cue].copy()
        cue_rows.extend([{**tag,**r} for r in cues[['subject','run','block','reference_block','time','y']].to_dict('records')])
        local=[]
        for event_id,e in events.iterrows():
            h=cues[(cues.reference_block==e.block)&(cues.time>=e.onset)&(cues.time<e.offset)]
            available=d[(d.reference_block==e.block)&(d.time>=e.onset)&(d.time<e.offset)]
            local.append({**tag,**e.to_dict(),'event_id':int(event_id),'detected':not h.empty,
                'observable':not available.empty,'latency_s':h.time.min()-e.onset if len(h) else np.nan})
        event_rows.extend(local);local=pd.DataFrame(local)
        for subject,p in d.groupby('subject'):
            e=local[local.subject==subject];c=cues[cues.subject==subject]
            minutes=audit.loc[audit.subject==subject,'annotated_minutes'].sum()
            nonfreeze=audit.loc[audit.subject==subject,'nonfreeze_rows'].sum()/fa.FS/60
            available=p.coverage_s.sum()/60;false=int((c.y==0).sum());detected=int(e.detected.sum())
            subjects.append({**tag,'subject':subject,**fa.metrics(p.y,p.prediction,p.probability),
                'minutes':minutes,'nonfreeze_minutes':nonfreeze,'available_minutes':available,
                'decision_coverage':available/minutes,'false_cues':false,'cues':len(c),
                'false_cues_per_minute':false/minutes,'false_cues_per_nonfreeze_minute':false/nonfreeze,
                'false_cues_per_available_minute':false/available,'events':len(e),
                'events_detected':detected,'events_observable':int(e.observable.sum()),
                'event_sensitivity':detected/len(e) if len(e) else np.nan,
                'median_latency_s':e.latency_s.median() if detected else np.nan,
                'cue_precision':c.y.mean() if len(c) else np.nan})
    subjects=pd.DataFrame(subjects);summary=[]
    for condition,d in subjects.groupby('condition',sort=False):
        s=fa.summarize(d);s['condition']=condition;summary.append(s)
    return subjects,pd.DataFrame(event_rows),pd.DataFrame(cue_rows),pd.concat(summary,ignore_index=True)


def run_engineering_analysis(force=False):
    paths=[Path(__file__),fa.ROOT/'fog_analysis.py',fa.ROOT/'fog_quality.py',
           fa.OUT/'features_4s.parquet',fa.OUT/'feature_approach_predictions.parquet',
           fa.OUT/'tables/feature_approach_folds.csv',fa.OUT/'tables/annotated_events.csv']
    signature={str(p.relative_to(fa.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    marker=fa.OUT/'engineering_signature.json'
    if not force and marker.exists() and json.loads(marker.read_text())==signature:
        return pd.read_csv(fa.OUT/'tables/engineering_summary.csv')
    frame=pd.read_parquet(fa.OUT/'features_4s.parquet')
    recordings,audit,events,_=fa.load_data(write=False)
    annotations=pd.read_csv(fa.OUT/'tables/annotation_blocks.csv')
    conditions={'original':frame,**sensor_conditions(recordings,annotations)}
    cols=fa.feature_columns(frame,3,'frequency');X=frame[cols].to_numpy();y=frame.y.to_numpy();groups=frame.subject.to_numpy()
    oldfolds=pd.read_csv(fa.OUT/'tables/feature_approach_folds.csv')
    expected=pd.read_parquet(fa.OUT/'feature_approach_predictions.parquet')
    expected=expected[expected.model=='LDA-frequency']
    predictions=[];folds=[];grid=[]
    with threadpool_limits(limits=1):
        for held_out in sorted(frame.subject.unique()):
            tr=np.flatnonzero(groups!=held_out);te=np.flatnonzero(groups==held_out)
            training=sorted(set(groups[tr]));assert held_out not in training
            inner_context=CueContext(frame.iloc[tr],events[events.subject.isin(training)])
            best=None;best_parameter=None;best_inner=None;assignments=[]
            inner_splits=list(GroupKFold(n_splits=3).split(X[tr],y[tr],groups[tr]))
            for it,iv in inner_splits:
                train_subjects=sorted(set(groups[tr[it]]));val_subjects=sorted(set(groups[tr[iv]]))
                assert not set(train_subjects)&set(val_subjects)
                assert held_out not in train_subjects+val_subjects
                assignments.append(dict(training=train_subjects,validation=val_subjects))
            for parameter in ['auto',.1]:
                inner=np.full(len(tr),np.nan)
                for it,iv in inner_splits:
                    model=fa.estimator('LDA',parameter).fit(X[tr[it]],y[tr[it]])
                    inner[iv]=model.predict_proba(X[tr[iv]])[:,1]
                assert np.isfinite(inner).all()
                for threshold in THRESHOLDS:
                    for votes in VOTES:
                        for cooldown in COOLDOWNS:
                            sens,burden,_=inner_context.score(inner,threshold,votes,cooldown)
                            feasible=burden<=TARGET_FALSE_CUES+1e-12
                            grid.append(dict(subject=held_out,parameter=str(parameter),threshold=threshold,
                                votes=votes,cooldown_s=cooldown,inner_event_sensitivity=sens,
                                inner_false_cues_per_available_minute=burden,feasible=feasible))
                            score=(sens,-burden)
                            if feasible and (best is None or score>best[0]):
                                best=(score,threshold,votes,cooldown);best_parameter=parameter;best_inner=burden
            assert best is not None  # The explicit silent candidate guarantees feasibility.
            _,threshold,votes,cooldown=best
            tuned=fa.estimator('LDA',best_parameter).fit(X[tr],y[tr])
            old=oldfolds[(oldfolds.subject==held_out)&(oldfolds.model=='LDA')&
                         (oldfolds.feature_approach=='frequency')].iloc[0]
            old_parameter='auto' if old.parameter=='auto' else float(old.parameter)
            reference=fa.estimator('LDA',old_parameter).fit(X[tr],y[tr])
            np.testing.assert_allclose(reference.predict_proba(X[te])[:,1],
                expected[expected.subject==held_out].probability.to_numpy(),rtol=1e-8,atol=1e-9)
            folds.append(dict(subject=held_out,training_subjects=json.dumps(training),
                inner_splits=json.dumps(assignments),parameter=str(best_parameter),threshold=threshold,
                votes=votes,cooldown_s=cooldown,target_false_cues=TARGET_FALSE_CUES,
                inner_event_sensitivity=best[0][0],inner_false_cues_per_available_minute=best_inner,
                serialized_model_bytes=len(pickle.dumps(tuned))))
            print(f'Outer {held_out}: threshold={threshold:.2f}, votes={votes}, cooldown={cooldown:g}s; '
                  f'inner sensitivity={best[0][0]:.3f}, burden={best_inner:.3f}/min',flush=True)
            for condition,cf in conditions.items():
                cf=cf[cf.subject==held_out].reset_index(drop=True)
                context=CueContext(cf,events[events.subject==held_out])
                for label,model,th,v,cd in [('LDA-frequency',reference,float(old.threshold),2,2.),
                                          ('LDA-cue-aware',tuned,threshold,votes,cooldown)]:
                    p=cf[['subject','run','block','reference_block','time','y','freeze_fraction','coverage_s']].copy()
                    probability=model.predict_proba(cf[cols].to_numpy())[:,1]
                    p['probability']=probability;p['prediction']=(probability>=th).astype(int)
                    p['cue']=False;p.loc[context.cue_indices(probability,th,v,cd),'cue']=True
                    p['model']=label;p['condition']=condition
                    predictions.append(p)
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_parquet(fa.OUT/'engineering_predictions.parquet',index=False)
    pd.DataFrame(folds).to_csv(fa.OUT/'tables/engineering_fold_parameters.csv',index=False)
    pd.DataFrame(grid).to_csv(fa.OUT/'tables/engineering_inner_grid.csv',index=False)
    subjects,ev,cues,summary=evaluate_actions(pred,events,audit)
    for name,d in [('subject_metrics',subjects),('events',ev),('cues',cues),('summary',summary)]:
        d.to_csv(fa.OUT/f'tables/engineering_{name}.csv',index=False)
    # Same participant resampling supports paired comparisons of frozen outer predictions.
    rng=np.random.default_rng(fa.SEED);paired=[]
    original=subjects[subjects.condition=='original']
    for metric in ['event_sensitivity','false_cues_per_available_minute','balanced_accuracy','median_latency_s']:
        t=original.pivot(index='subject',columns='model',values=metric).dropna()
        delta=(t['LDA-cue-aware']-t['LDA-frequency']).to_numpy()
        boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        paired.append(dict(metric=metric,cue_aware_minus_reference=delta.mean(),lo=lo,hi=hi,participants=len(delta)))
    pd.DataFrame(paired).to_csv(fa.OUT/'tables/engineering_paired.csv',index=False)
    ev['duration_bin']=pd.cut(ev.duration,[0,2,5,10,np.inf],right=False,labels=['<2 s','2–<5 s','5–<10 s','≥10 s'])
    duration=ev[ev.condition=='original'].groupby(['model','duration_bin'],observed=True).agg(
        events=('detected','size'),detected=('detected','sum'),event_sensitivity=('detected','mean')).reset_index()
    duration.to_csv(fa.OUT/'tables/engineering_event_duration.csv',index=False)
    marker.write_text(json.dumps(signature,indent=2))
    return summary

if __name__=='__main__':run_engineering_analysis()
