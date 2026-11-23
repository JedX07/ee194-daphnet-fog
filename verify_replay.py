"""Verify replay timing/coverage display and independent timestamp cue labels."""
import json
import numpy as np
import pandas as pd
from replay_plot import decision_intervals,unavailable_intervals,view_cues
from fog_analysis import OUT


def verify_replay():
    p=pd.DataFrame(dict(block=['a','a','b','b'],time=[0,.5,2,2.5],coverage_s=[.5,.2,.5,.1],prediction=[1,0,1,1]))
    spans=decision_intervals(p,.25,2.55)
    np.testing.assert_allclose(np.array([r[:2] for r in spans]),[[.25,.5],[.5,.7],[2,2.5],[2.5,2.55]])
    np.testing.assert_allclose(unavailable_intervals(spans,.25,2.55),[[.7,2]])
    events=pd.DataFrame(dict(run=['r'],onset=[1.],offset=[1.2]))
    cues=pd.DataFrame(dict(run=['r']*5,time=[-.1,.25,1.,1.2,2.55]))
    c=view_cues(cues,events,'r',.25,2.55)
    assert c.time.tolist()==[.25,1.,1.2]
    assert c.in_annotated_freeze.tolist()==[False,True,False]
    stats=json.loads((OUT/'replay_view.json').read_text())
    assert stats['cues_during_freezing']==1 and stats['false_cues']==8
    c=pd.read_csv(OUT/'tables/replay_display_cues.csv')
    np.testing.assert_array_equal(c.y.to_numpy().astype(bool),c.in_annotated_freeze.to_numpy())
    assert len(c)==9
    print('Passed: left-edge held decisions, clipped availability, no bridging of quality gaps, half-open event/viewport boundaries and unchanged nine-cue reference example (one in-freeze, eight false).')

if __name__=='__main__':verify_replay()
