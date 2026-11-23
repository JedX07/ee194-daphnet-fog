"""QC audit, before/after display and coverage-aware correction summary."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfilt,sosfilt_zi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fog_analysis import ROOT,OUT,FS

def _make_quality_figure(blocks,flags):
    """Separate recorded measurements, usable output and mutually exclusive states."""
    import json
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    blue='#256e94';red='#ba4c3e';gray='#a9b5bd';ink='#233f50'
    fig=plt.figure(figsize=(12,7),facecolor='white')
    fig.suptitle('Why some sensor samples are excluded',x=.08,y=.98,ha='left',
        fontsize=17,fontweight='bold',color=ink)
    fig.text(.08,.935,'Recorded signal → quality check → causal filter → usable signal',fontsize=11,color='#617784')
    outer=fig.add_gridspec(2,1,left=.09,right=.98,top=.85,bottom=.17,hspace=.68)
    first=flags[(flags.run=='S06R01')&(flags.reason=='amplitude_limit')].iloc[0]
    examples=[('S06R01',{'ankle':2,'thigh':5,'trunk':8}[first.sensor],float(first.onset),
               f'A   {first.sensor.capitalize()} sensor: a sudden spike'),
              ('S10R01',8,2520.343,'B   Trunk sensor: readings drop to zero')]
    diagnostics=[]
    for row,(run,col,center,title) in enumerate(examples):
        a=np.loadtxt(ROOT/f'dataset/{run}.txt',dtype=np.int32);t=a[:,0]/1000
        start=center-1.5;stop=center+1.5
        filtered=np.full(len(a),np.nan)
        # State 0 = rejected; 1 = filter settling; 2 = usable; 3 = outside experiment.
        state=np.full(len(a),3,dtype=np.int8);state[a[:,-1]!=0]=0
        sos=butter(4,20,fs=FS,output='sos')
        for block in blocks[blocks.run==run].itertuples():
            if t[block.lo]>=stop or t[block.hi-1]<start:continue
            state[block.lo:block.hi]=1
            if block.hi-block.lo<=FS:continue
            x=a[block.lo:block.hi,col]/1000.
            y,_=sosfilt(sos,x,zi=sosfilt_zi(sos)*x[0])
            filtered[block.lo+FS:block.hi]=y[FS:]
            state[block.lo+FS:block.hi]=2
        keep=(t>=start)&(t<stop)
        times=t[keep]-center;raw=a[keep,col]/1000;out=filtered[keep];states=state[keep]
        assert np.array_equal(np.isfinite(out),states==2)
        # RLE gives disjoint spans; overlapping sensor flags never darken a region.
        changes=np.r_[0,np.flatnonzero(np.diff(states)!=0)+1,len(states)]
        spans=[(float(times[lo]),float(times[hi] if hi<len(times) else min(1.5,times[-1]+1/FS)),int(states[lo]))
            for lo,hi in zip(changes[:-1],changes[1:])]
        grid=outer[row].subgridspec(1,2,wspace=.22)
        recorded=fig.add_subplot(grid[0,0]);accepted=fig.add_subplot(grid[0,1],sharex=recorded)
        recorded.plot(times,raw,color='#718390',lw=1.3,zorder=2)
        bad=states==0
        recorded.scatter(times[bad],raw[bad],color=red,s=21,zorder=3)
        accepted.plot(times,out,color=blue,lw=1.6,zorder=3)
        recorded.set_title(title+'\n'+run+' · recorded vertical acceleration',loc='left',fontsize=10.5,color=ink,pad=10)
        accepted.set_title('Usable filtered signal'+(' · detail scale' if row==0 else ''),loc='left',fontsize=10.5,color=ink,pad=10)
        for left,right,value in spans:
            if value==0:
                accepted.axvspan(left,right,facecolor='#fbece8',edgecolor='none',zorder=0)
            elif value==1:
                accepted.axvspan(left,right,facecolor='#eef1f3',edgecolor='#bdc7ce',hatch='////',lw=0,zorder=0)
        if row==0:
            peak=int(np.argmax(np.abs(raw)))
            recorded.set_ylim(-.5,max(9,float(raw.max())*1.18))
            recorded.axhline(8,color='#7f8b94',ls='--',lw=1)
            recorded.text(-1.43,8.35,'8 g rejection rule',fontsize=8,color='#687b88')
            recorded.annotate(f'{raw[peak]:.2f} g spike\nRejected before filtering',
                xy=(times[peak],raw[peak]),xytext=(.35,11.2),fontsize=9,color=red,
                arrowprops=dict(arrowstyle='->',color=red,lw=.9))
            v=out[np.isfinite(out)];margin=max(.015,float(np.ptp(v))*.4)
            accepted.set_ylim(float(v.min()-margin),float(v.max()+margin))
            accepted.text(.56,.52,'Filter restarting\nfor 1 second',transform=accepted.get_xaxis_transform(),
                ha='center',va='center',fontsize=9,color='#6b7d8b')
            accepted.set_ylabel('Acceleration (g)\n(enlarged scale)',fontsize=9)
        else:
            for ax in [recorded,accepted]:ax.set_ylim(-.07,.78)
            recorded.annotate('Zero readings: sensor unavailable',xy=(.65,0),xytext=(-.3,.28),
                fontsize=9,color=red,arrowprops=dict(arrowstyle='->',color=red,lw=.9))
            accepted.text(.75,.37,'No usable signal\nafter the dropout',ha='center',va='center',fontsize=10,color=red)
            accepted.set_ylabel('Acceleration (g)',fontsize=9)
        recorded.set_ylabel('Acceleration (g)',fontsize=9)
        for ax in [recorded,accepted]:
            ax.set_xlim(-1.5,1.5);ax.tick_params(labelsize=9)
            ax.set_xlabel('Seconds from spike onset' if row==0 else 'Seconds from dropout onset',fontsize=9)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['left','bottom']].set_color('#c6d0d7')
            ax.grid(axis='y',alpha=.12)
        diagnostics.append(dict(run=run,center_s=center,channel_column=col,visible_samples=len(times),
            rejected_samples=int((states==0).sum()),settling_samples=int((states==1).sum()),
            usable_samples=int((states==2).sum()),max_absolute_raw_g=float(np.abs(raw).max()),
            state_intervals=[dict(start_s=l,stop_s=r,state=v) for l,r,v in spans]))
    handles=[Line2D([],[],color='#718390',label='Recorded measurement'),
        Line2D([],[],color=blue,label='Usable filtered signal'),Patch(facecolor=red,label='Rejected sample'),
        Patch(facecolor='#eef1f3',edgecolor='#bdc7ce',hatch='////',label='Filter restarting (1 s)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.045),ncol=4,frameon=False,fontsize=9)
    fig.text(.53,.021,'The 8 g gate is an analysis heuristic. Gaps remain empty; classification also requires a complete trailing window.',
        ha='center',fontsize=8.5,color='#617784')
    for ext in ['png']:fig.savefig(OUT/f'figures/quality_control.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    (OUT/'quality_view.json').write_text(json.dumps(dict(design='recorded_vs_usable',examples=diagnostics),indent=2))


def make_quality_outputs():
    audit=pd.read_csv(OUT/'tables/recording_audit.csv')
    blocks=pd.read_csv(OUT/'tables/valid_blocks.csv')
    flags=pd.read_csv(OUT/'tables/quality_flags.csv')
    summary=pd.read_csv(OUT/'tables/summary.csv')
    _make_quality_figure(blocks,flags)
    oldpath=OUT/'archive/pre_quality_fix/tables/summary.csv'
    comparison_path=OUT/'tables/quality_fix_comparison.csv'
    comparisons=[]
    previous={}
    if oldpath.exists():
        old=pd.read_csv(oldpath)
        previous=old[(old.window_s==4)&(old.sensors==3)].set_index('model').balanced_accuracy.to_dict()
    elif comparison_path.exists() and comparison_path.stat().st_size>1:
        old=pd.read_csv(comparison_path)
        previous=old.set_index('model').previous_balanced_accuracy.to_dict()
    for family in ['LDA','LR']:
        if family not in previous:continue
        after=summary[(summary.model==family)&(summary.window_s==4)&(summary.sensors==3)].iloc[0]
        comparisons.append(dict(model=family,previous_balanced_accuracy=previous[family],
            corrected_balanced_accuracy=after.balanced_accuracy,
            corrected_event_sensitivity=after.event_sensitivity,
            corrected_false_cues_per_available_minute=after.pooled_false_cues_per_available_minute,
            decision_coverage=after.pooled_decision_coverage))
    columns=['model','previous_balanced_accuracy','corrected_balanced_accuracy',
        'corrected_event_sensitivity','corrected_false_cues_per_available_minute','decision_coverage']
    pd.DataFrame(comparisons,columns=columns).to_csv(comparison_path,index=False)
    primary=summary[(summary.window_s==4)&(summary.sensors==3)&summary.model.isin(['LDA','LR'])]
    text=f'''# Data-quality correction

The primary analysis now applies quality gates **before** any low-pass filter, window or feature calculation. Original source files are unchanged. Historical comparison values are preserved in `tables/quality_fix_comparison.csv`; obsolete full snapshots have been removed and are not needed to reproduce the current project. Prior results are superseded by the corrected outputs.

1. Within annotated experiment time, reject a sample if any sensor has all three axes exactly zero, or any axis exceeds 8,000 mg in absolute value.
2. Apply one common mask across all three sensors to every configuration. Thus different sensor counts use the same quality-controlled exposure; this deliberately sacrifices usable ankle-only data when another sensor is unavailable.
3. Split at each rejected interval. Never concatenate across gaps, interpolate a long outage, clip amplitudes or carry filter state across rejected samples.
4. Reinitialize the causal fourth-order 20-Hz low-pass filter at each valid segment, allow one second of settling, and require a complete trailing window. Cue persistence/cooldown state resets at the same segment boundary.
5. Keep the **original 237 events and their original boundaries** for evaluation. Events spanning a quality gap are not split, relabeled or dropped; missed/unobservable events remain in the denominator.

The 8-g cutoff is a conservative analysis heuristic supported by locally observed abrupt, repeated large-value bursts returning to their prior signal level. It is **not a verified hardware limit** and was not selected to maximize accuracy. A full nested refit at 16 g, with the same all-zero rejection rule, measures sensitivity to that choice. Both policies were introduced after the original results were inspected and require independent validation.

## What was excluded

- Total annotated experiment exposure: {audit.annotated_minutes.sum():.3f} min.
- Rejected unique samples: {audit.rejected_samples.sum():,}, or {audit.rejected_samples.sum()/FS/60:.3f} min.
- Exposure passing the sample quality gate: {audit.usable_minutes.sum():.3f} min.
- Rejected freezing samples: {audit.rejected_freeze_samples.sum():,}.
- S03R03: the entire annotated portion is unavailable because its thigh sensor is all zero.
- S10R01: partial thigh and trunk dropouts are rejected, along with flagged amplitude bursts.

`tables/quality_flags.csv` identifies each rejected sensor interval and reason. `tables/quality_coverage.csv` counts unique affected samples without double-counting simultaneous sensor failures. `tables/annotation_blocks.csv` preserves original experiment blocks; `tables/valid_blocks.csv` contains the usable subsegments and their original-block mapping.

## Coverage-aware scoring

Classification metrics use only valid decisions. Each decision contributes exposure from its endpoint until the next 0.5-s update or the segment end, whichever comes first. Primary false-cue burden divides by this **decision-available time**, excluding dropouts, settling and window startup. Total-annotated-time rates are retained as separately named secondary columns. Original event denominators are retained regardless of availability; coverage is reported alongside all-event sensitivity.

'''
    for r in primary.itertuples():
        text+=f'- {r.model}, 4 s / 3 sensors: decision coverage {r.pooled_decision_coverage:.1%}; balanced accuracy {r.balanced_accuracy:.3f}; macro all-event sensitivity {r.event_sensitivity:.3f}; pooled false cues per available minute {r.pooled_false_cues_per_available_minute:.3f}.\n'
    text+='\nBefore/after accuracy differences reflect changed training data and eligible test windows; they are not a paired comparison on identical windows and do not establish a performance gain.\n'
    (OUT/'DATA_QUALITY.md').write_text(text)
    return audit

if __name__=='__main__':make_quality_outputs()
