"""Targeted checks for consequential timing, indexing and labeling behavior."""
import numpy as np
import pandas as pd
from fog_analysis import feature_vector, feature_columns, matlab_baseline, cues_for, metrics, FS
from fog_analysis import extract,evaluate
from fog_quality import quality_segments

def verify():
    t=np.arange(256)/FS
    low=feature_vector(np.tile(np.sin(2*np.pi*1*t)[:,None],(1,9)))
    high=feature_vector(np.tile(np.sin(2*np.pi*5*t)[:,None],(1,9)))
    assert high[4] > low[4]+5, 'Freeze index must distinguish 5 Hz from 1 Hz'
    assert np.allclose(feature_vector(np.tile(np.sin(2*np.pi*1*t)[:,None],(1,9)),'time'),
                       feature_vector(np.tile(np.sin(2*np.pi*5*t)[:,None],(1,9)),'time'))
    assert feature_vector(np.ones((256,9)),'time').shape==(18,)
    assert feature_vector(np.ones((256,9)),'frequency').shape==(27,)
    columns=['subject','ankle_forward_rms','ankle_forward_log_fi','trunk_forward_rms']
    assert feature_columns(columns,1,'time')==['ankle_forward_rms']
    assert feature_columns(columns,3,'frequency')==['ankle_forward_log_fi']
    # Only vertical ankle signal is active. Wrong channel mapping gives no predictions.
    a=np.zeros((512,11),dtype=int); a[:,0]=(np.arange(512)*1000/FS).astype(int)
    a[:,2]=(1500*np.sin(2*np.pi*5*np.arange(512)/FS)).astype(int); a[:,-1]=2
    blocks=pd.DataFrame([dict(subject='S01',run='S01R01',block='a',lo=0,hi=512)])
    base=matlab_baseline({'S01R01':a},blocks)
    assert base.prediction.eq(1).all() and len(base)==8
    assert base.time.iloc[0]==a[256,0]/1000
    pred=pd.DataFrame(dict(subject=['S01']*8,run=['r']*8,block=['a']*6+['b']*2,
        time=[0,.5,1,1.5,2,2.5,3,3.5],prediction=[1]*8,y=[1]*8))
    cues=cues_for(pred)
    assert np.allclose(cues.time,[.5,2.5,3.5]), 'Persistence, cooldown and block reset'
    assert np.allclose(cues_for(pred,persistence=3).time,[1.0])
    assert np.allclose(cues_for(pred,cooldown_s=4).time,[.5,3.5])
    m=metrics([0,0],[0,0])
    assert np.isnan(m['sensitivity']) and m['specificity']==1
    # A rejected spike and dropout must not leak through filter state or windows.
    a=np.zeros((1024,11),dtype=np.int32)
    a[:,0]=(np.arange(len(a))*1000/FS).astype(int)
    a[:,1:10]=np.tile([100,1000,100],3);a[:,-1]=1
    a[250,2]=20000;a[500:700,4:7]=0
    rawblocks=pd.DataFrame([dict(subject='S01',run='r',block='parent',lo=0,hi=len(a),seconds=16)])
    segments,flags,totals=quality_segments({'r':a},rawblocks)
    assert list(zip(segments.lo,segments.hi))==[(0,250),(251,500),(700,1024)]
    assert totals.rejected_samples.iloc[0]==201
    frame,_=extract({'r':a},segments,2,save=False)
    assert np.allclose(frame['ankle_vertical_rms'],1.0)
    assert frame.reference_block.eq('parent').all()
    changed=a.copy();changed[250,2]=30000;changed[:,-1]=2
    seg2,_,_=quality_segments({'r':changed},rawblocks)
    pd.testing.assert_frame_equal(segments,seg2)
    # Reference events span original annotation blocks, not QC fragments.
    pred=frame[['subject','run','block','time','y','freeze_fraction','reference_block','coverage_s']].copy()
    pred['prediction']=1;pred['probability']=.9;pred['model']='test';pred['window_s']=2;pred['sensors']=3
    pred['y']=1
    ev=pd.DataFrame([dict(subject='S01',run='r',block='parent',onset=0.,offset=16.,duration=16.)])
    audit=pd.DataFrame([dict(subject='S01',annotated_minutes=16/60,nonfreeze_rows=1024)])
    sm,em,cu=evaluate(pred,ev,audit)
    assert em.detected.iloc[0] and len(em)==1
    assert 0<sm.decision_coverage.iloc[0]<1
    print('Passed spectral, baseline-channel, endpoint, cue-state and absent-class checks.')

if __name__=='__main__': verify()
