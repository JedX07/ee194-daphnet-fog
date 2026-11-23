"""Figures and transparent interpretation of the cue-aware/stress extension."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from engineering_analysis import run_engineering_analysis,TARGET_FALSE_CUES
from fog_analysis import OUT,ROOT

COLORS={'LDA-frequency':'#256e94','LDA-cue-aware':'#bd6135'}
LABELS={'LDA-frequency':'Classification-tuned','LDA-cue-aware':'Cue-aware'}
CONDITION_LABELS={'original':'Original','rotation_30deg':'30° rotation','gain_110pct':'+10% gain','trunk_dropout_20pct':'20% trunk outage'}

def save(fig,name):
    for ext in ['png']:fig.savefig(OUT/f'figures/{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)

def make_engineering_report():
    summary=run_engineering_analysis()
    subjects=pd.read_csv(OUT/'tables/engineering_subject_metrics.csv')
    duration=pd.read_csv(OUT/'tables/engineering_event_duration.csv')
    folds=pd.read_csv(OUT/'tables/engineering_fold_parameters.csv')
    paired=pd.read_csv(OUT/'tables/engineering_paired.csv')
    original=summary[summary.condition=='original'].set_index('model')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for model,r in original.iterrows():
        x=r.false_cues_per_available_minute;y=r.event_sensitivity
        xerr=np.array([[x-r.false_cues_per_available_minute_lo],[r.false_cues_per_available_minute_hi-x]])
        yerr=np.array([[y-r.event_sensitivity_lo],[r.event_sensitivity_hi-y]])
        axs[0].errorbar(x,y,xerr=xerr,yerr=yerr,fmt='o',capsize=4,color=COLORS[model],label=LABELS[model],markersize=8)
    axs[0].axvline(TARGET_FALSE_CUES,color='#666666',ls='--',label='Inner tuning target')
    axs[0].set(xlabel='Macro false cues / available min',ylabel='Macro all-event sensitivity',ylim=(0,1),
        xlim=(0,max(original.false_cues_per_available_minute_hi)*1.08),title='A  Held-out operating trade-off')
    axs[0].legend(frameon=False,fontsize=8,loc='lower right')
    bins=['<2 s','2–<5 s','5–<10 s','≥10 s'];x=np.arange(4)
    for model,offset in [('LDA-frequency',-.17),('LDA-cue-aware',.17)]:
        d=duration[duration.model==model].set_index('duration_bin').loc[bins]
        axs[1].bar(x+offset,d.event_sensitivity,.3,color=COLORS[model],label=LABELS[model])
    axs[1].set(xticks=x,xticklabels=bins,xlabel='Original annotated event duration',ylabel='Pooled event sensitivity',
        ylim=(0,1.05),title='B  Short episodes remain difficult')
    axs[1].legend(frameon=False,fontsize=8)
    save(fig,'engineering_tradeoffs')
    conditions=list(CONDITION_LABELS);x=np.arange(len(conditions))
    fig,axs=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for model in COLORS:
        d=summary[summary.model==model].set_index('condition').loc[conditions]
        axs[0].plot(x,d.event_sensitivity,'o-',color=COLORS[model],label=LABELS[model])
    axs[0].set(ylabel='Macro all-event sensitivity',ylim=(0,1),title='A  Frozen models under sensor stress')
    axs[0].legend(frameon=False,fontsize=8)
    d=summary[summary.model=='LDA-cue-aware'].set_index('condition').loc[conditions]
    axs[1].bar(x,d.pooled_decision_coverage,color=['#91b6c9']*3+['#bd6135'])
    for i,v in enumerate(d.pooled_decision_coverage):axs[1].text(i,v+.02,f'{v:.1%}',ha='center',fontsize=9)
    axs[1].set(ylabel='Decision-available / annotated time',ylim=(0,1.08),title='B  Quality gates expose lost availability')
    for ax in axs:ax.set(xticks=x,xticklabels=[CONDITION_LABELS[c] for c in conditions]);ax.tick_params(axis='x',rotation=15)
    save(fig,'sensor_stress')
    selected=subjects[(subjects.condition=='original')&(subjects.model=='LDA-cue-aware')].set_index('subject')
    fig,ax=plt.subplots(figsize=(11,3.4),layout='constrained')
    x=np.arange(len(folds));order=folds.subject
    ax.plot(x,folds.inner_false_cues_per_available_minute,'o-',color='#256e94',label='Inner validation (9 participants)')
    ax.plot(x,selected.loc[order,'false_cues_per_available_minute'],'s-',color='#bd6135',label='Outer held-out participant')
    ax.axhline(TARGET_FALSE_CUES,color='#666666',ls='--',label='Illustrative 2/min target')
    ax.set(xticks=x,xticklabels=order,ylabel='False cues / available min',title='An average training constraint does not guarantee each new participant')
    ax.legend(frameon=False,fontsize=8,ncol=3)
    save(fig,'constraint_generalization')
    pred=pd.read_parquet(OUT/'engineering_predictions.parquet')
    events=pd.read_csv(OUT/'tables/annotated_events.csv')
    from replay_plot import plot_comparison,comparison_thresholds
    e=events[events.run=='S01R01'].iloc[0];start=e.onset-8;stop=e.offset+8
    fig=plot_comparison(pred[pred.condition=='original'],events,'S01R01',start,stop,
        comparison_thresholds('S01'),'Fixed first event · S01R01 · held-out scores and frozen cues',time_origin=e.onset)
    save(fig,'cue_aware_replay')
    r=original.loc['LDA-frequency'];q=original.loc['LDA-cue-aware']
    reduction=1-q.pooled_false_cues_per_available_minute/r.pooled_false_cues_per_available_minute
    macro_reduction=1-q.false_cues_per_available_minute/r.false_cues_per_available_minute
    worst=float(selected.false_cues_per_available_minute.max())
    dropout=summary[(summary.condition=='trunk_dropout_20pct')&(summary.model=='LDA-cue-aware')].iloc[0]
    text=f'''# Cue-aware engineering study and sensor stress tests

## Question and study status

Can a training-selected controller reduce nuisance cueing, and what sensitivity, delay and availability are sacrificed? This is an **exploratory extension** conducted after the original feature comparisons. The fixed architecture is frequency-domain LDA, four-second windows and all three sensors. The data still comprise ten laboratory participants; these experiments do not add participants or external validation.

## Training-only operating-point selection

Each outer fold reserves one participant. On the other nine, three grouped inner folds generate out-of-participant scores for LDA shrinkage `auto` and `0.1`. The inner grid jointly selects shrinkage, threshold (0.2–0.9 by 0.1, plus an explicitly silent 1.01 candidate), persistence (1/2/3 decisions) and cooldown (2/4/8 seconds). It maximizes participant-macro event sensitivity subject to mean false cues per available minute ≤ 2, breaking ties toward lower burden. The target is an illustrative engineering choice, not a clinically agreed requirement. All original training-participant events remain in the inner denominator. The selected pipeline is refitted on the nine training participants and tested once on the held-out participant. Fold membership, inner split membership, every candidate and the selected parameters are saved.

The reference is the independently reproduced frequency-domain LDA whose threshold optimizes inner balanced accuracy, followed by the original two-vote/two-second controller. Its original held-out scores were reproduced to numerical tolerance before comparison.

## Held-out trade-off

- Primary participant-macro false-cue burden: **{r.false_cues_per_available_minute:.2f} → {q.false_cues_per_available_minute:.2f} per available minute** ({macro_reduction:.1%} reduction).
- Secondary pooled false-cue burden: **{r.pooled_false_cues_per_available_minute:.2f} → {q.pooled_false_cues_per_available_minute:.2f} per available minute** ({reduction:.1%} reduction).
- Participant-macro all-event sensitivity: **{r.event_sensitivity:.1%} → {q.event_sensitivity:.1%}**.
- Mean participant median latency among detected episodes: **{r.median_latency_s:.2f} → {q.median_latency_s:.2f} seconds**.
- Pooled decision coverage: **{q.pooled_decision_coverage:.1%}**, unchanged between the two original-input systems.
- Macro held-out false-cue rate: **{q.false_cues_per_available_minute:.2f}/min**. Individual participant rates reach **{worst:.2f}/min**, so the mean inner constraint is not a guarantee for every new patient.

This is a measured trade-off, not an across-the-board improvement. Lower nuisance burden costs missed events and longer conditional latency. Even the quieter pooled setting corresponds to about **{q.pooled_false_cues_per_available_minute*60:.0f} false cues per available hour**; reduction alone does not establish practical acceptability. The cue-aware system detects {duration[(duration.model=='LDA-cue-aware')&(duration.duration_bin=='<2 s')].event_sensitivity.iloc[0]:.1%} of the 48 events shorter than two seconds. Paired intervals resample the same participants, condition on fitted folds and are exploratory; they do not establish clinical utility or include model-refitting uncertainty.

## Frozen-model sensor stress tests

Outer-test inputs alone are perturbed: (1) all triaxial sensors rotated 30° about the vertical axis, (2) all axes multiplied by 1.10, or (3) trunk axes forced to zero over the last 20% of annotated samples in each recording. Quality gating, segmentation, causal filtering, warmup and feature extraction are rerun on the altered raw inputs. Models, scaling, thresholds and controller parameters remain frozen. The original events are never removed. The implemented rotation mixes x/z and leaves the designated vertical y axis unchanged. A gravity vector aligned with y is therefore unchanged; arbitrary pitch/roll and gravitational projections are not tested. Rotation is a coordinate transform, not a full biomechanical model of sensor displacement. Trunk outage tests missing input, not removal and reattachment. Repeated physical remounting sessions and held-out session evaluation remain necessary. The fault schedules are illustrative simulations, not estimates of real fault prevalence.

Under the defined trunk outage, cue-aware macro all-event sensitivity becomes **{dropout.event_sensitivity:.1%}** and decision coverage becomes **{dropout.pooled_decision_coverage:.1%}**. This exposes why accuracy measured only on retained windows can hide a system's unavailability. Abstention prevents classification of missing values but does not recover missed events or constitute validated fault repair.

## Engineering decision

Retain both frozen operating points for the research prototype: the classification-tuned reference prioritizes event detection; the cue-aware candidate provides a quantified lower-burden option for laboratory replay. A user-informed acceptable miss/false-cue/latency trade-off must be agreed before choosing a clinical operating point. A standalone low-sensor device also needs a separate availability study because these comparisons use a common three-sensor quality mask. Next steps are independent daily-living validation, target-device measurements and approved prospective evaluation of whether cueing helps walking.

## Reproducibility

`engineering_analysis.py` produces fold/grid audits, held-out stress predictions and outcome tables. `engineering_report.py` creates four figure sets and this interpretation. Tables: `engineering_summary.csv`, `engineering_subject_metrics.csv`, `engineering_fold_parameters.csv`, `engineering_inner_grid.csv`, `engineering_events.csv`, `engineering_paired.csv` and `engineering_event_duration.csv`. Model selection and simulated faults are disclosed, rather than inferred from favorable test results.
'''
    (OUT/'ENGINEERING_RESULTS.md').write_text(text)
    sync_manuscript()
    return summary

def sync_manuscript():
    import re
    path=OUT/'MANUSCRIPT.md';extension=OUT/'ENGINEERING_RESULTS.md'
    if not path.exists() or not extension.exists():return
    main=re.sub(r'\n<!-- ENGINEERING_START -->.*?<!-- ENGINEERING_END -->\n?', '',path.read_text(),flags=re.S)
    body=extension.read_text().replace('# Cue-aware engineering study and sensor stress tests',
        '## Supplement: cue-aware engineering study and sensor stress tests',1)
    path.write_text(main+'\n\n<!-- ENGINEERING_START -->\n'+body+'\n<!-- ENGINEERING_END -->\n')

if __name__=='__main__':make_engineering_report()
