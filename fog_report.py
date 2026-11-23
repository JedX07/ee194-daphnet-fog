"""Create publication-style figures and a measurement-backed manuscript draft."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from fog_analysis import ROOT, OUT, FS, SEED

COLORS={'LDA':'#256e94','LR':'#bd6135','FI-fixed':'#61666d'}

def save(fig,name):
    fig.savefig(OUT/f'figures/{name}.png',dpi=200,bbox_inches='tight')
    plt.close(fig)

def mdtable(df):
    headers=list(df.columns)
    lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    for row in df.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(str(v) for v in row)+' |')
    return '\n'.join(lines)

def paired_comparison(subjects):
    d=subjects[(subjects.window_s==4)&(subjects.sensors==3)].copy()
    rng=np.random.default_rng(SEED); rows=[]
    for metric in ['balanced_accuracy','sensitivity','precision','event_sensitivity','false_cues_per_available_minute']:
        table=d.pivot(index='subject',columns='model',values=metric).dropna(subset=['LR','LDA'])
        dif=(table.LR-table.LDA).to_numpy()
        boot=dif[rng.integers(0,len(dif),(2000,len(dif)))].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        rows.append(dict(metric=metric,LR_minus_LDA=dif.mean(),lo=lo,hi=hi,participants=len(dif)))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'tables/primary_paired_comparison.csv',index=False)
    return result

def make_participant_figure(subs):
    """Keep absent-class specificity separate from two-class balanced accuracy."""
    selected = subs[(subs.window_s==4)&(
        ((subs.model.isin(['LDA','LR']))&(subs.sensors==3))|
        ((subs.model=='FI-fixed')&(subs.sensors==1)))].copy()
    negative_only = sorted(selected.loc[selected.sensitivity.isna(),'subject'].unique())
    positive = sorted(set(selected.subject)-set(negative_only))
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained',
        gridspec_kw={'width_ratios':[4,1.5]})
    for ax,members,metric,title in [(axes[0],positive,'balanced_accuracy','A  Both classes: balanced accuracy'),
                                  (axes[1],negative_only,'specificity','B  No freezing: specificity')]:
        for family,count,offset in [('LDA',3,-.22),('LR',3,0),('FI-fixed',1,.22)]:
            d=selected[selected.model==family].set_index('subject').loc[members]
            ax.bar(np.arange(len(members))+offset,d[metric],width=.21,color=COLORS[family],
                label=f'{family}, {count} sensor'+('s' if count>1 else ''))
        ax.set(xticks=np.arange(len(members)),xticklabels=members,ylim=(0,1),
            ylabel='Balanced accuracy' if metric=='balanced_accuracy' else 'Specificity',title=title)
    axes[0].legend(frameon=False,ncol=3,fontsize=8,loc='lower left')
    save(fig,'participant_performance')


def make_report():
    from fog_robustness import run_sensor_sensitivity
    run_sensor_sensitivity()
    from quality_report import make_quality_outputs
    make_quality_outputs()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white',
        'axes.labelcolor':'#293440','text.color':'#293440','pdf.fonttype':42})
    summary=pd.read_csv(OUT/'tables/summary.csv')
    subs=pd.read_csv(OUT/'tables/subject_metrics.csv')
    audit=pd.read_csv(OUT/'tables/recording_audit.csv')
    events=pd.read_csv(OUT/'tables/annotated_events.csv')
    ev=pd.read_csv(OUT/'tables/event_results.csv')
    cues=pd.read_csv(OUT/'tables/cue_log.csv')
    pred=pd.read_parquet(OUT/'out_of_subject_predictions.parquet')
    cohort=audit.groupby('subject')[['annotated_minutes','freeze_minutes']].sum()
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    x=np.arange(len(cohort)); axs[0].bar(x,cohort.annotated_minutes,color='#c6dce5',label='Non-freezing')
    axs[0].bar(x,cohort.freeze_minutes,color=COLORS['LR'],label='Freezing')
    axs[0].set(xticks=x,xticklabels=cohort.index,ylabel='Annotated time (min)',title='A  Exposure by participant')
    axs[0].tick_params(axis='x',rotation=45); axs[0].legend(frameon=False)
    axs[1].hist(events.duration,bins=np.arange(0,65,2),color=COLORS['LDA'],edgecolor='white')
    axs[1].set(xlabel='Annotated event duration (s)',ylabel='Events',title='B  Event durations (0–64 s view)')
    axs[1].text(.97,.95,f'n = {len(events)}; max = {events.duration.max():.1f} s',ha='right',va='top',transform=axs[1].transAxes)
    save(fig,'cohort')

    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,family in zip(axs,['LDA','LR']):
        tab=summary[summary.model==family].pivot(index='window_s',columns='sensors',values='balanced_accuracy')
        im=ax.imshow(tab,vmin=.5,vmax=1,cmap='YlGnBu',aspect='auto')
        for i in range(len(tab)):
            for j in range(len(tab.columns)):
                ax.text(j,i,f'{tab.iloc[i,j]:.3f}',ha='center',va='center',color='white' if tab.iloc[i,j]>.8 else '#192b3a')
        ax.set(xticks=[0,1,2],xticklabels=['Ankle','+ Thigh','+ Trunk'],
            yticks=[0,1,2],yticklabels=tab.index,xlabel='Sensor subset',ylabel='Trailing window (s)',title=family)
    fig.colorbar(im,ax=axs,label='Participant-macro balanced accuracy',shrink=.8)
    save(fig,'ablations')

    make_participant_figure(subs)

    from replay_plot import make_replay_figure
    make_replay_figure()

    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    labels=[]
    for i,(family,count) in enumerate([('FI-fixed',1),('LDA',3),('LR',3)]):
        d=ev[(ev.model==family)&(ev.window_s==4)&(ev.sensors==count)]
        s=subs[(subs.model==family)&(subs.window_s==4)&(subs.sensors==count)]
        label=f'{family}\n{count} sensors'; labels.append(label)
        axs[0].bar(i,d.detected.mean(),color=COLORS[family])
        axs[1].bar(i,s.false_cues.sum()/s.available_minutes.sum(),color=COLORS[family])
        lat=d.loc[d.detected,'latency_s'].dropna()
        if len(lat):
            axs[2].plot(np.sort(lat),np.arange(1,len(lat)+1)/len(lat),color=COLORS[family],label=family)
    for ax in axs[:2]: ax.set(xticks=[0,1,2],xticklabels=labels)
    axs[0].set(ylabel='Detected / all annotated events',ylim=(0,1),title='A  Pooled cue-event sensitivity')
    axs[1].set(ylabel='False cues / decision-available min',title='B  Cue burden')
    axs[2].set(xlabel='First-cue latency (s)',ylabel='Cumulative fraction of detected events',title='C  Latency conditional on detection')
    axs[2].legend(frameon=False); save(fig,'events')

    paired=paired_comparison(subs)
    comparison=summary[(summary.window_s==4)&(((summary.sensors==3)&summary.model.isin(['LDA','LR']))|
        ((summary.sensors==1)&summary.model.isin(['LDA','LR','FI-fixed'])))].copy()
    fields=['model','sensors','balanced_accuracy','sensitivity','precision','event_sensitivity','false_cues_per_available_minute','median_latency_s']
    formatted=comparison[fields].copy()
    for name in fields[2:]:
        formatted[name]=comparison.apply(lambda r:f'{r[name]:.3f} [{r[name+"_lo"]:.3f}, {r[name+"_hi"]:.3f}]',axis=1)
    formatted.to_csv(OUT/'tables/manuscript_primary_table.csv',index=False)
    text=[]
    text.append(f'Across {len(audit)} recordings from {audit.subject.nunique()} participants, the local files contain '
        f'{audit.rows.sum():,} samples, {audit.annotated_minutes.sum():.2f} annotated minutes and {len(events)} '
        f'contiguous freeze episodes. Freeze exposure is {audit.freeze_minutes.sum():.2f} minutes '
        f'({100*audit.freeze_minutes.sum()/audit.annotated_minutes.sum():.1f}% of annotated time).')
    for family in ['LDA','LR']:
        r=summary[(summary.model==family)&(summary.window_s==4)&(summary.sensors==3)].iloc[0]
        text.append(f'For the primary 4-second, three-sensor {family} model, participant-macro balanced accuracy was '
            f'{r.balanced_accuracy:.3f} (95% participant bootstrap interval {r.balanced_accuracy_lo:.3f}–{r.balanced_accuracy_hi:.3f}), '
            f'sensitivity {r.sensitivity:.3f}, and precision {r.precision:.3f}. '
            f'Macro cue-event sensitivity was {r.event_sensitivity:.3f}; pooled event sensitivity was '
            f'{r.pooled_event_sensitivity:.3f}. The controller produced {r.pooled_false_cues_per_available_minute:.3f} false cues '
            f'per decision-available minute (pooled). The mean of participant median latencies among detected events was '
            f'{r.median_latency_s:.2f} seconds.')
    difference=paired[paired.metric=='balanced_accuracy'].iloc[0]
    text.append(f'The paired participant-macro balanced-accuracy difference (LR minus LDA) was '
        f'{difference.LR_minus_LDA:.3f}, with a 95% bootstrap interval of {difference.lo:.3f}–{difference.hi:.3f}. '
        'This exploratory interval is conditional on the fitted folds; no multiplicity-adjusted superiority claim is made.')
    text.append('A cue here means a simulated timestamp, not measured therapeutic benefit. All latency summaries condition '
        'on detection and should be interpreted alongside missed events. The exploratory ablations do not provide an '
        'unbiased performance estimate for a configuration chosen after inspecting the results.')
    sensitivity=pd.read_csv(OUT/'tables/sensor_quality_summary.csv')
    text.append('The audit identified an entirely zero-valued thigh sensor throughout S03R03’s annotated portion. '
        'S10R01 also contains partial thigh/trunk dropouts. The corrected primary analysis rejects all-zero sensor '
        'vectors and values exceeding 8 g before filtering, splits at every rejected interval, and refits all models. '
        'A threshold-sensitivity analysis repeats the primary models at 16 g. '
        + ' '.join(f'{r.model} then had macro balanced accuracy {r.balanced_accuracy:.3f} '
            f'and macro cue-event sensitivity {r.event_sensitivity:.3f} at 16 g.' for r in sensitivity.itertuples())
        + ' This is a quality-control sensitivity analysis, not external validation or a rule for repairing sensor dropout.')
    text.append(f'The common sample quality gate retains {audit.usable_minutes.sum():.2f} of {audit.annotated_minutes.sum():.2f} annotated minutes; settling and full-window requirements reduce decision coverage further. All 237 original events remain in the scoring denominator. See DATA_QUALITY.md for interval-level exclusions and coverage.')
    results='\n\n'.join(text)
    (OUT/'RESULTS.md').write_text(results)
    manuscript=f'''# Wearable Accelerometer Detection of Freezing of Gait in Parkinson’s Disease

**Authors:** Tyler Jung, Misk, Jeddy Xu, Xixa Leka, Jiya Naik.

**Research manuscript draft — retrospective computational study.**

## Abstract

**Objective.** Evaluate interpretable accelerometer classifiers and their simulated cueing behavior in unseen participants with Parkinson’s disease.

**Methods.** All 17 local Daphnet recordings were audited. LDA and logistic regression used causal filtering, RMS, variance and spectral features from 2-, 4- and 6-second trailing windows. Sensor subsets comprised ankle; ankle and thigh; or all three locations. Nested participant-separated validation used ten outer leave-one-subject-out folds and three inner grouped folds, with training-only scaling, hyperparameter and decision-threshold selection. The primary comparison used 4-second windows and three sensors. A fixed historical freeze-index detector provided an ankle-only reference. A controller required two positive decisions and imposed a 2-second refractory interval.

**Results.** {results}

**Conclusion.** The supplied data support a reproducible comparison of recognition and simulated cue burden. The experiment does not establish clinical benefit or daily-living generalization.

## 1. Introduction

Freezing of gait in Parkinson’s disease motivates systems that infer movement state and issue assistance cues. The supplied Bächlin et al. preprint describes an accelerometer-based detection and auditory-cueing system [1]. This project examines the recognition and engineering questions defined in the supplied final proposal. It compares two interpretable classifiers and the supplied detector core under a participant-separated evaluation. It does not attempt to reproduce a treatment study.

## 2. Materials and methods

### 2.1 Data and source review

All supplied substantive files are listed with byte counts and SHA-256 hashes in `tables/source_inventory.csv`. Both PDFs, the README, HTML documentation, five MATLAB files, one MATLAB plotting backup and three images were reviewed. All 17 recordings were parsed in full. The public release describes three triaxial sensors at 64 Hz and labels 0 (outside experiment), 1 (non-freezing) and 2 (freezing) [1,2]. All runs of a participant are evaluated together. S04 and S10 have no observed freezing. Per-recording and per-channel audits are provided. The local labels contain {len(events)} contiguous freeze episodes. No labels were edited.

### 2.2 Causal processing

Outside-experiment rows are excluded. Within experiment time, any all-zero triaxial sensor vector or any axis magnitude above 8,000 mg marks the sample unavailable. This fixed amplitude gate is an analysis heuristic, not a verified sensor limit; 16,000 mg is evaluated by full nested refitting as a sensitivity check. A common all-three-sensor mask is used for every configuration to avoid confounding sensor count with data availability. The policy was introduced after the earlier analysis and is not a preregistered decision. Original events remain unchanged. Rejected intervals, experiment boundaries or timestamp gaps over 32 ms split the data; no interpolation or concatenation crosses these gaps. Learned models use acceleration in g and a fourth-order causal Butterworth low-pass filter at 20 Hz with first-sample initialization. After one second of settling, complete trailing windows produce decisions every 0.5 seconds. Filter and controller states reset at quality-segment boundaries; no window crosses a rejected interval or recording boundary. The current label is the last sample’s annotation; mixed windows are retained.

Each axis contributes RMS, population variance, log locomotor power (0.5 ≤ f < 3 Hz), log freeze power (3 ≤ f ≤ 8 Hz), and log power ratio. Power uses a mean-removed rectangular periodogram and disjoint bin sums, with a 1e-10 floor. Each sensor contributes 15 features. Sensor count is a nested subset, not all possible placements.

### 2.3 Estimation and validation

For each configuration, outer LOSO holds out one participant. Three-fold GroupKFold on the nine outer-training participants selects LDA shrinkage (auto or 0.1), or logistic-regression C (0.01, 0.1 or 1), and thresholds 0.10–0.90 by 0.05. The inner objective is mean participant balanced accuracy; for a single-class participant it is recall of the available class. Each StandardScaler is fitted inside its training pipeline [3,4]. Logistic regression uses balanced class weights, L2 regularization and 2,000 maximum iterations. Seed is 2026. The chosen pipeline is refitted on the outer-training set, then predicts the outer-test participant. The 4-second, three-sensor comparison is primary; the remaining ablations are exploratory.

### 2.4 Historical detector

The fixed detector uses raw ankle vertical acceleration, a 256-point FFT, 0.5-second hop, FI > 3 and total band energy ≥ 2¹² in the supplied MATLAB convention. Its one-based frequency-bin indexing, shared boundary bin, trapezoidal integration scale and initial sample offset are preserved. The subject-indexed thresholds in the supplied demonstration script are not used. This analysis resets at valid-block boundaries and scores endpoints without the original transition-tolerance rule, so published sensitivity/specificity values are not directly comparable. Ankle-only learned models provide sensor-matched references; the detector is not a modern optimized baseline.

### 2.5 Controller and outcomes

Two consecutive positive predictions permit a cue if at least 2 seconds have elapsed since the prior cue. Cues repeat under sustained positive predictions. Controller state resets at block boundaries. A false cue occurs at a non-freezing timestamp. An event is detected only if a cue lies inside its annotated half-open interval. Latency measures onset to first in-event cue, conditional on detection. Missed and unobservable events remain in sensitivity denominators. No onset/offset grace period is used. Primary false-cue rates use decision-available exposure: each endpoint contributes up to the next 0.5-second update, truncated at its quality-segment boundary. Dropouts, filter settling and window startup therefore contribute no available exposure. Full-annotated-time rates are retained separately. Decision coverage and original all-event sensitivity prevent abstention from being mistaken for successful recognition. Quality segments map back to original event blocks; events spanning a rejected interval are never fragmented or dropped.

Participant-macro outcomes give each eligible participant equal weight. Absent-class sensitivity, precision with no positive predictions, and event sensitivity without events are undefined and omitted only from their respective macro means. Single-class balanced accuracy is available-class recall. Pooled event sensitivity and false-cue rate are also supplied. Percentile intervals use 2,000 whole-participant bootstrap resamples conditional on fitted predictions; paired differences resample the same subjects. These intervals do not refit models or constitute multiplicity-controlled hypothesis tests.

### 2.6 Computational measurements

Host feature timing includes filtering all channels, feature extraction and Python record construction. Single-decision and batch prediction timing are reported separately. Float64 input buffer bytes and serialized model sizes are estimates of component storage; they do not measure peak RAM, energy or embedded execution. Full runtime and installed package versions are retained.

## 3. Results

{results}

Table 1 reports participant-macro point estimates and 95% participant bootstrap intervals at 4 seconds. Latency is the mean of participant medians among detected events. This differs from a pooled event median.

{mdtable(formatted)}

Figure 1: participant exposure and event duration (`figures/cohort.png`). Figure 2: fixed illustrative out-of-subject replay (`figures/replay.png`). Figure 3: all exploratory window/sensor ablations (`figures/ablations.png`). Figure 4: participant heterogeneity (`figures/participant_performance.png`). Figure 5: pooled controller outcomes and conditional latency distributions (`figures/events.png`). Full per-subject counts, event detections, cue timestamps, selected fold parameters and compute costs accompany the manuscript.

## 4. Discussion

Classification and cueing are different outcomes: persistence and refractory timing can suppress short freezes while limiting repeated triggers. High detected-event latency performance can conceal missed episodes, so sensitivity must accompany latency. Participant-level outcomes expose variability obscured by pooling large numbers of overlapping windows. Inclusion of the two non-freezing participants permits an assessment of nuisance cueing, but not their event sensitivity.

The sample comprises ten participants recorded under a laboratory protocol. Training cohorts overlap across LOSO folds, the confidence intervals condition on the fitted models, and the many exploratory configurations create selection risk. There is no independent replication cohort. Neither observed cue timing nor offline detection establishes therapeutic efficacy; cueing does not change the prerecorded trajectory. Clinical response, end-to-end hardware latency and acceptability remain unmeasured.

The source acquisition study included sessions with and without auditory assistance. The sample-level release used here does not identify those intervention conditions; the present model comparison therefore does not stratify by them or infer an untreated natural history. This is another reason replayed cue timestamps cannot estimate a treatment effect.

Additional limitations are uncertain annotation boundaries, strict endpoint labeling, differing startup grids and preprocessing for the historical baseline, a limited hyperparameter search, fixed cue logic, no external probability calibration, and no validated repair or fallback decoder for missing sensors. Sensor count changes information as well as dimensionality; all possible placements were not compared. All-zero sensor vectors are rejected; individual zero-valued axes are retained. Amplitude gating is a heuristic, and reduced decision coverage is reported. Demographic subgroup inference is not supported by the supplied sample-level files. Host benchmarks cannot establish wearable resource requirements.

Future work should lock a model and operating point before external daily-living validation, specify acceptable false-cue burden, evaluate sensor failure, and study assistance prospectively under an appropriate approved protocol.

## 5. Conclusion

This release provides a complete audit, nested participant-separated classifier comparison, and causal cue simulation for the supplied project proposal. Its outputs quantify recognition, missed episodes, false-cue burden and timing while separating those results from unmeasured clinical effects.

## Data, code and reproducibility

Original user files remain intact. `Daphnet_FoG_Research.ipynb` executes the full analysis; `fog_analysis.py` implements it, `verify_analysis.py` checks important behaviors, and `fog_report.py` generates this draft. CSV and Parquet files retain fold, prediction, event and cue audit trails. `requirements-lock.txt` and `environment.json` document dependencies. All results are generated from the local release; no external patient data were added.

## Data provenance

This analysis uses the supplied de-identified public release. The original documentation reports local ethics approval for the acquisition study [1]. No new participant recruitment or intervention occurred in this computational project. 

## References

[1] Bächlin M, Plotnik M, Roggen D, Maidan I, Hausdorff JM, Giladi N, Tröster G. Wearable Assistant for Parkinson’s Disease Patients With the Freezing of Gait Symptom. IEEE Transactions on Information Technology in Biomedicine. 2010;14(2):436–446. Supplied preprint in `doc/`.

[2] Daphnet Freezing of Gait. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait. DOI: https://doi.org/10.24432/C56K78.

[3] scikit-learn. Common pitfalls and recommended practices. https://scikit-learn.org/stable/common_pitfalls.html.

[4] scikit-learn. GroupKFold. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html.

[5] Final Project Proposal. Supplied project document.
'''
    (OUT/'MANUSCRIPT.md').write_text(manuscript)
    from engineering_report import sync_manuscript
    sync_manuscript()
    from spectral_report import sync_manuscript as sync_signal_methods
    sync_signal_methods()
    print('Saved five figure sets, paired comparisons, results and manuscript draft.')

if __name__=='__main__': make_report()
