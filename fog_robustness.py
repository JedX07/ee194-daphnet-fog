"""Amplitude-gate sensitivity: repeat primary models at 16 g versus primary 8 g."""
import pandas as pd
import hashlib
import json
from threadpoolctl import threadpool_limits
from fog_analysis import ROOT,OUT,nested_fit,evaluate,summarize,load_data,extract
from fog_quality import SENSITIVITY_LIMIT_MG

def run_sensor_sensitivity():
    signature={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [OUT/'features_4s.parquet',OUT/'tables/recording_audit.csv',
         ROOT/'fog_analysis.py',ROOT/'fog_robustness.py',ROOT/'fog_quality.py']}
    marker=OUT/'sensor_quality_signature.json'
    if marker.exists() and json.loads(marker.read_text())==signature:
        return pd.read_csv(OUT/'tables/sensor_quality_summary.csv')
    recordings,audit,events,blocks=load_data(limit_mg=SENSITIVITY_LIMIT_MG,write=False)
    frame,_=extract(recordings,blocks,4,save=False)
    preds=[];folds=[]
    with threadpool_limits(limits=1):
        for family in ['LDA','LR']:
            print(f'Refitting amplitude-gate sensitivity: {family}, 16-g limit',flush=True)
            p,f=nested_fit(frame,family,3,4);preds.append(p);folds.append(f)
    predictions=pd.concat(preds,ignore_index=True)
    predictions.to_parquet(OUT/'sensor_quality_predictions.parquet',index=False)
    pd.concat(folds).to_csv(OUT/'tables/sensor_quality_folds.csv',index=False)
    audit.to_csv(OUT/'tables/sensor_quality_16g_audit.csv',index=False)
    subjects,ev,cues=evaluate(predictions,events,audit)
    result=summarize(subjects)
    for name,data in [('sensor_quality_subject_metrics',subjects),('sensor_quality_events',ev),
                      ('sensor_quality_cues',cues),('sensor_quality_summary',result)]:
        data.to_csv(OUT/f'tables/{name}.csv',index=False)
    marker.write_text(json.dumps(signature,indent=2))
    return result
