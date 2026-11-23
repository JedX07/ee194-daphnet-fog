"""Label-independent, causal sample quality gates applied before filtering.

The amplitude limit is an explicit analysis heuristic, not a verified hardware
range. Both 8 g (primary) and 16 g (sensitivity) are reported, not tuned to accuracy.
No interpolation, clipping, deletion from the original files, or future data use.
"""
import numpy as np
import pandas as pd

PRIMARY_LIMIT_MG=8000
SENSITIVITY_LIMIT_MG=16000

def quality_segments(recordings, annotation_blocks, limit_mg=PRIMARY_LIMIT_MG):
    blocks=[]; flags=[]; totals=[]
    for b in annotation_blocks.itertuples():
        a=recordings[b.run][b.lo:b.hi]
        sensor=a[:,1:10].reshape(-1,3,3)
        zero=np.all(sensor==0,axis=2)
        amplitude=np.any(np.abs(sensor.astype(np.int64))>limit_mg,axis=2)
        bad=np.any(zero|amplitude,axis=1)
        for sensor_id,name in enumerate(['ankle','thigh','trunk']):
            for reason,mask in [('all_zero_vector',zero[:,sensor_id]),
                                ('amplitude_limit',amplitude[:,sensor_id])]:
                edges=np.diff(np.r_[False,mask,False].astype(np.int8))
                for lo,hi in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
                    flags.append(dict(subject=b.subject,run=b.run,reference_block=b.block,
                        sensor=name,reason=reason,lo=int(b.lo+lo),hi=int(b.lo+hi),
                        onset=a[lo,0]/1000,
                        offset=(a[hi,0]/1000 if hi<len(a) else a[hi-1,0]/1000+1/64),
                        samples=int(hi-lo),seconds=(hi-lo)/64,limit_mg=limit_mg))
        edges=np.diff(np.r_[False,~bad,False].astype(np.int8))
        for lo,hi in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            blocks.append(dict(subject=b.subject,run=b.run,block=f'{b.block}_q{lo}',
                reference_block=b.block,lo=int(b.lo+lo),hi=int(b.lo+hi),seconds=(hi-lo)/64))
        totals.append(dict(subject=b.subject,run=b.run,annotated_samples=len(a),
            rejected_samples=int(bad.sum()),zero_samples=int(np.any(zero,axis=1).sum()),
            amplitude_samples=int(np.any(amplitude,axis=1).sum()),
            rejected_freeze_samples=int((bad&(a[:,-1]==2)).sum()),
            usable_samples=int((~bad).sum()),usable_nonfreeze_samples=int(((~bad)&(a[:,-1]==1)).sum())))
    columns=['subject','run','reference_block','sensor','reason','lo','hi','onset','offset','samples','seconds','limit_mg']
    flags=pd.DataFrame(flags,columns=columns)
    totals=pd.DataFrame(totals).groupby(['subject','run'],as_index=False).sum(numeric_only=True)
    totals['usable_minutes']=totals.usable_samples/64/60
    totals['usable_nonfreeze_minutes']=totals.usable_nonfreeze_samples/64/60
    totals['quality_coverage']=totals.usable_samples/totals.annotated_samples
    return pd.DataFrame(blocks),flags,totals
