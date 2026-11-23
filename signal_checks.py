"""Sampling-clock, streaming-state and future-invariance checks for the FoG pipeline."""
import json
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfilt,sosfilt_zi,sos2tf,group_delay
import fog_analysis as fa
from fog_quality import quality_segments

def run_signal_checks():
    rows=[]
    for path in sorted((fa.ROOT/'dataset').glob('*.txt')):
        t=np.loadtxt(path,dtype=np.int32,usecols=0)
        expected=t[0]+np.arange(len(t))*1000/fa.FS
        rows.append(dict(run=path.stem,span_estimated_hz=(len(t)-1)/((t[-1]-t[0])/1000),
            inverse_median_interval_hz=1000/np.median(np.diff(t)),
            maximum_nominal_clock_error_ms=float(np.max(np.abs(t-expected))),
            maximum_gap_ms=int(np.diff(t).max())))
    sampling=pd.DataFrame(rows)
    assert sampling.maximum_nominal_clock_error_ms.max()<1
    sampling.to_csv(fa.OUT/'tables/sampling_clock_check.csv',index=False)
    sos=butter(4,20,fs=fa.FS,output='sos')
    rng=np.random.default_rng(fa.SEED);x=rng.normal(size=(2048,9))
    zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:]
    complete,_=sosfilt(sos,x,axis=0,zi=zi)
    errors={}
    for size in [1,17,64,127]:
        state=zi.copy();pieces=[]
        for lo in range(0,len(x),size):
            chunk,state=sosfilt(sos,x[lo:lo+size],axis=0,zi=state);pieces.append(chunk)
        error=float(np.max(np.abs(np.concatenate(pieces)-complete)))
        assert error<1e-12;errors[str(size)]=error
    n=2048;t=np.arange(n)/fa.FS
    a=np.zeros((n,11),dtype=np.int32);a[:,0]=np.floor(t*1000).astype(np.int32);a[:,-1]=1
    sensor=np.column_stack([100*np.sin(2*np.pi*t),1000+80*np.sin(2*np.pi*5*t),100*np.cos(2*np.pi*t)])
    a[:,1:10]=np.tile(np.rint(sensor).astype(np.int32),(1,3));a[400:416,4:7]=0
    rawblocks=pd.DataFrame([dict(subject='S01',run='synthetic',block='synthetic',lo=0,hi=n,seconds=n/fa.FS)])
    b,_,_=quality_segments({'synthetic':a},rawblocks)
    original,_=fa.extract({'synthetic':a},b,4,save=False)
    changed=a.copy();changed[1200:,1:10]=20000
    b2,_,_=quality_segments({'synthetic':changed},rawblocks)
    future_changed,_=fa.extract({'synthetic':changed},b2,4,save=False)
    left=original[original.time<1000/fa.FS];right=future_changed[future_changed.time<1000/fa.FS]
    pd.testing.assert_frame_equal(left.reset_index(drop=True),right.reset_index(drop=True))
    f=np.array([1.,3.,5.,8.]);_,delay=group_delay(sos2tf(sos),w=f,fs=fa.FS)
    pd.DataFrame(dict(frequency_hz=f,group_delay_samples=delay,group_delay_ms=delay/fa.FS*1000)).to_csv(
        fa.OUT/'tables/filter_group_delay.csv',index=False)
    result=dict(stream_chunk_max_absolute_errors=errors,future_change_cut_sample=1200,
        verified_unchanged_before_sample=1000,prefix_rows_verified=len(left),
        sampling_clock_max_error_ms=float(sampling.maximum_nominal_clock_error_ms.max()),
        group_delay_note='Frequency-specific linear-filter delay; not total event-detection latency.',
        first_4s_decision_after_segment_start_s=(fa.FS+4*fa.FS-1)/fa.FS)
    (fa.OUT/'signal_validation.json').write_text(json.dumps(result,indent=2))
    print('Verified sampling clock, stateful streaming and independence from future samples.')
    return result

if __name__=='__main__':run_signal_checks()
