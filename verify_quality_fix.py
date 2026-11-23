"""Validate real-data gating, window bounds, event retention and exposure accounting."""
import hashlib
import numpy as np
import pandas as pd
from fog_analysis import ROOT,OUT,FS

def verify_quality_fix():
    blocks=pd.read_csv(OUT/'tables/valid_blocks.csv')
    events=pd.read_csv(OUT/'tables/annotated_events.csv')
    audit=pd.read_csv(OUT/'tables/recording_audit.csv')
    raw={p.stem:np.loadtxt(p,dtype=np.int32) for p in (ROOT/'dataset').glob('*.txt')}
    assert 'S03R03' not in set(blocks.run)
    assert len(events)==237
    for b in blocks.itertuples():
        a=raw[b.run][b.lo:b.hi]
        assert (a[:,-1]!=0).all()
        assert (np.abs(a[:,1:10].astype(np.int64))<=8000).all()
        assert not (a[:,1:10].reshape(-1,3,3)==0).all(axis=2).any()
        assert b.reference_block in set(events.block)|set(pd.read_csv(OUT/'tables/annotation_blocks.csv').block)
    for seconds in [2,4,6]:
        frame=pd.read_parquet(OUT/f'features_{seconds}s.parquet')
        joined=frame[['block','time','run']].merge(blocks[['block','lo','hi']],on='block',validate='many_to_one')
        for run,d in joined.groupby('run'):
            stamps=np.rint(d.time.to_numpy()*1000).astype(np.int64)
            ix=np.searchsorted(raw[run][:,0],stamps)
            assert np.array_equal(raw[run][ix,0],stamps)
            assert (ix>=d.lo.to_numpy()+FS+seconds*FS-1).all()
            assert (ix<d.hi.to_numpy()).all()
    pred=pd.read_parquet(OUT/'out_of_subject_predictions.parquet')
    for seconds,d in pred[pred.model!='FI-fixed'].groupby('window_s'):
        reference=None
        for _,config in d.groupby(['model','sensors']):
            keys=config[['block','time']].sort_values(['block','time']).reset_index(drop=True)
            if reference is None: reference=keys
            else: pd.testing.assert_frame_equal(reference,keys)
    measured=pd.read_csv(OUT/'tables/subject_metrics.csv')
    for _,g in measured.groupby(['model','window_s','sensors']):
        assert len(g)==10 and g.events.sum()==237
        assert (g.available_minutes<=g.minutes+1e-9).all()
        assert np.allclose(g.false_cues_per_available_minute,g.false_cues/g.available_minutes)
    ev=pd.read_csv(OUT/'tables/event_results.csv')
    assert len(ev)==237*19
    assert not (ev.detected&~ev.observable).any()
    cues=pd.read_csv(OUT/'tables/cue_log.csv')
    for b,d in cues.groupby('reference_block'):
        es=events[events.block==b];truth=np.zeros(len(d),bool)
        for e in es.itertuples(): truth|=(d.time.to_numpy()>=e.onset)&(d.time.to_numpy()<e.offset)
        assert np.array_equal(truth,d.y.to_numpy()==1)
    inv=pd.read_csv(OUT/'tables/source_inventory.csv')
    for r in inv.itertuples(): assert hashlib.sha256((ROOT/r.path).read_bytes()).hexdigest()==r.sha256
    print('Passed QC bounds, clean filter/window inputs, all-event retention, common comparison grids, available-time rates, cue labels and source preservation.')

if __name__=='__main__':verify_quality_fix()
