"""Honest replay views: scores, discrete states and cue events use separate axes.

Plots consume frozen predictions; cue classification uses original half-open event
intervals. Coverage is respected at viewport edges and across quality gaps.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fog_analysis import ROOT, OUT, FS

BLUE='#256e94'; AMBER='#d99a3d'; GREEN='#277762'; RED='#bd493b'
PALE='#e8edf0'; INK='#293b47'


def decision_intervals(pred,start,stop):
    rows=[]
    for block,d in pred.groupby('block',sort=False):
        d=d.sort_values('time');t=d.time.to_numpy()
        coverage=d.coverage_s.to_numpy() if 'coverage_s' in d else np.full(len(d),.5)
        ends=t+coverage
        if len(t)>1:ends[:-1]=np.minimum(ends[:-1],t[1:])
        for a,b,value in zip(t,ends,d.prediction):
            lo=max(start,float(a));hi=min(stop,float(b))
            if hi>lo:rows.append((lo,hi,int(value),block))
    return sorted(rows,key=lambda r:r[0])


def unavailable_intervals(intervals,start,stop):
    result=[];cursor=start
    for a,b,*_ in intervals:
        if a>cursor+1e-8:result.append((cursor,a))
        cursor=max(cursor,b)
    if cursor<stop-1e-8:result.append((cursor,stop))
    return result


def view_cues(cues,events,run,start,stop):
    selected=cues[(cues.run==run)&(cues.time>=start)&(cues.time<stop)].copy()
    match=np.zeros(len(selected),bool)
    times=selected.time.to_numpy()
    for e in events[events.run==run].itertuples():
        match|=(times>=e.onset)&(times<e.offset)
    selected['in_annotated_freeze']=match
    return selected


def shade_events(ax,events,run,start,stop,origin):
    for e in events[events.run==run].itertuples():
        lo=max(start,e.onset);hi=min(stop,e.offset)
        if hi>lo:ax.axvspan(lo-origin,hi-origin,color=AMBER,alpha=.17,zorder=0)


def draw_score(ax,pred,events,run,start,stop,threshold,origin=0):
    spans=decision_intervals(pred,start,stop)
    for a,b in unavailable_intervals(spans,start,stop):
        ax.axvspan(a-origin,b-origin,facecolor='#f3f3f3',edgecolor='#b6bdc2',hatch='////',linewidth=0,zorder=0)
    shade_events(ax,events,run,start,stop,origin)
    # Each endpoint value is held only for its saved available interval.
    for _,g in pred.groupby('block',sort=False):
        g=g.sort_values('time');t=g.time.to_numpy();v=g.probability.to_numpy()
        ends=t+g.coverage_s.to_numpy()
        if len(t)>1:ends[:-1]=np.minimum(ends[:-1],t[1:])
        keep=(ends>start)&(t<stop)
        t=t[keep];v=v[keep];ends=ends[keep]
        if len(t):
            breaks=np.r_[0,np.flatnonzero(t[1:]-ends[:-1]>1e-8)+1,len(t)]
            for lo,hi in zip(breaks[:-1],breaks[1:]):
                ax.step(np.r_[t[lo:hi],ends[hi-1]]-origin,
                    np.r_[v[lo:hi],v[hi-1]],where='post',color=BLUE,lw=1.7)
            ax.plot(t-origin,v,'o',color=BLUE,ms=2.5)
    ax.axhline(threshold,color='#64717b',ls='--',lw=1)
    ax.set(ylim=(-.03,1.03),ylabel='FoG score',xlim=(start-origin,stop-origin),yticks=[0,.5,1])
    ax.grid(axis='y',alpha=.14)
    return spans


def draw_cues(ax,cues,events,run,start,stop,origin=0):
    selected=view_cues(cues,events,run,start,stop)
    for match,y,color,marker in [(True,1,GREEN,'o'),(False,0,RED,'x')]:
        times=selected.loc[selected.in_annotated_freeze==match,'time'].to_numpy()-origin
        ax.hlines(y,start-origin,stop-origin,color='#e0e6e9',lw=.7)
        ax.vlines(times,y-.12,y+.12,color=color,lw=1.4)
        ax.scatter(times,np.full(len(times),y),marker=marker,color=color,s=37,zorder=3,linewidths=1.6)
    ax.set(yticks=[1,0],yticklabels=['During FoG','Outside FoG'],ylim=(-.4,1.4),xlim=(start-origin,stop-origin))
    return selected


def _style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines['left'].set_color('#c5cfd5');ax.spines['bottom'].set_color('#c5cfd5')
    ax.tick_params(labelsize=9,colors=INK)


def plot_replay(raw,pred,cues,events,run,start,stop,threshold,title,
                votes=2,cooldown_s=2,time_origin=None):
    from matplotlib.patches import FancyBboxPatch,Patch,Rectangle
    from matplotlib.lines import Line2D
    origin=0 if time_origin is None else time_origin
    p=pred[pred.run==run]
    spans=decision_intervals(p,start,stop)
    c=view_cues(cues,events,run,start,stop)
    hits=int(c.in_annotated_freeze.sum());false=len(c)-hits
    positive=sum(b-a for a,b,y,_ in spans if y)
    annotated=sum(max(0,min(stop,e.offset)-max(start,e.onset))
        for e in events[events.run==run].itertuples())
    fig=plt.figure(figsize=(12,7),facecolor='white')
    fig.add_artist(Rectangle((0,.925),1,.075,transform=fig.transFigure,
        facecolor='#173548',edgecolor='none',zorder=-1))
    fig.text(.03,.958,title,ha='left',va='center',fontsize=12.5,fontweight='bold',color='white')
    for x,label,value,color in [
        (.13,'ANNOTATED FREEZING',f'{annotated:.2f} s',INK),
        (.425,'PREDICTED FREEZING',f'{positive:.2f} s',BLUE),
        (.72,'CUES IN THIS VIEW',f'{hits} during FoG  /  {false} false',INK)]:
        fig.add_artist(FancyBboxPatch((x,.81),.26,.09,boxstyle='round,pad=0.005,rounding_size=0.012',
            transform=fig.transFigure,facecolor='#f1f5f8',edgecolor='#dce5eb',linewidth=.7,zorder=-1))
        fig.text(x+.014,.875,label,fontsize=8,color='#647783',va='center')
        fig.text(x+.014,.84,value,fontsize=15,fontweight='bold',color=color,va='center')
    grid=fig.add_gridspec(3,1,left=.13,right=.98,bottom=.17,top=.765,
        hspace=.43,height_ratios=[1.05,1.15,1.05])
    axs=[fig.add_subplot(grid[0])]
    axs.extend(fig.add_subplot(grid[i],sharex=axs[0]) for i in [1,2])
    t=raw[:,0]/1000;keep=(t>=start)&(t<stop)
    axs[0].plot(t[keep]-origin,raw[keep,2]/1000,color='#536e7e',lw=.8)
    shade_events(axs[0],events,run,start,stop,origin)
    axs[0].set_ylabel('Acceleration (g)',fontsize=9)
    axs[0].set_title('A   ANKLE SENSOR',loc='left',fontsize=9.5,fontweight='bold',color=INK,pad=8)
    draw_score(axs[1],p,events,run,start,stop,threshold,origin)
    axs[1].set_title(f'B   DECODER SCORE   ·   threshold {threshold:.2f}',loc='left',fontsize=9.5,fontweight='bold',color=INK,pad=8)
    # Discrete state and event lanes replace the mixed binary/cue axis.
    for y in [1,2]:
        axs[2].barh(y,stop-start,left=start-origin,height=.43,color='#fafafa',
            edgecolor='#bec9d0',hatch='////',linewidth=.3)
    annotation_keep=(np.r_[t[1:],t[-1]+1/FS]>start)&(t<stop)
    stamps=t[annotation_keep];labels=raw[annotation_keep,-1]
    if len(stamps):
        boundaries=np.r_[0,np.flatnonzero(np.diff(labels)!=0)+1,len(labels)]
        for lo,hi in zip(boundaries[:-1],boundaries[1:]):
            if labels[lo]==0:continue
            left=max(start,stamps[lo]);right=min(stop,stamps[hi] if hi<len(stamps) else stamps[-1]+1/FS)
            axs[2].barh(2,right-left,left=left-origin,height=.43,
                color=AMBER if labels[lo]==2 else PALE,edgecolor='none')
    for a,b,value,_ in spans:
        axs[2].barh(1,b-a,left=a-origin,height=.43,color=BLUE if value else PALE,edgecolor='none')
    axs[2].hlines(0,start-origin,stop-origin,color='#dce4e9',lw=1)
    for match,color,marker in [(True,GREEN,'o'),(False,RED,'x')]:
        times=c.loc[c.in_annotated_freeze==match,'time'].to_numpy()-origin
        axs[2].scatter(times,np.zeros(len(times)),color=color,marker=marker,s=48,linewidths=1.8,zorder=3)
    axs[2].set(yticks=[2,1,0],yticklabels=['Annotation','Prediction','Cue'],ylim=(-.45,2.5))
    axs[2].set_title('C   ANNOTATION, PREDICTION AND CUE TIMELINE',loc='left',fontsize=9.5,fontweight='bold',color=INK,pad=8)
    axs[2].set_xlabel('Recording time (s)' if time_origin is None else 'Time from annotated freeze onset (s)',fontsize=10)
    for ax in axs:
        _style(ax);ax.set_xlim(start-origin,stop-origin)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e7edf1',lw=.6)
    for ax in axs[:2]:ax.tick_params(labelbottom=False)
    handles=[Patch(facecolor=AMBER,label='Annotated FoG'),Patch(facecolor=BLUE,label='Predicted FoG'),
        Line2D([],[],color=GREEN,marker='o',ls='',label='Cue during FoG'),
        Line2D([],[],color=RED,marker='x',ls='',markeredgewidth=1.8,label='False cue'),
        Patch(facecolor='#fafafa',edgecolor='#bec9d0',hatch='////',label='Unavailable')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.56,.047),
        ncol=5,frameon=False,fontsize=8.5,handlelength=1.4,columnspacing=1.7)
    fig.text(.56,.023,f'Controller: {votes} positive decisions; {cooldown_s:g}-s cooldown. Counts refer to this view.',
        ha='center',fontsize=8.5,color='#647783')
    available=sum(b-a for a,b,_,_ in spans)
    stats=dict(run=run,view_start_s=start,view_stop_s=stop,threshold=float(threshold),
        cues_during_freezing=hits,false_cues=false,decision_available_s=available,
        positive_decision_s=positive,annotated_freeze_s=annotated,votes=int(votes),cooldown_s=float(cooldown_s),
        design='compact_timeline')
    return fig,stats


def plot_comparison(pred,events,run,start,stop,thresholds,title,time_origin=None):
    origin=0 if time_origin is None else time_origin
    models=[('LDA-frequency','Classification-tuned'),('LDA-cue-aware','Cue-aware')]
    fig,axs=plt.subplots(2,2,figsize=(11,4.7),sharex=True,sharey='row',layout='constrained',
        gridspec_kw={'height_ratios':[2.2,1]})
    fig.suptitle(title,x=.015,ha='left',fontsize=12,fontweight='bold',color=INK)
    for j,(model,label) in enumerate(models):
        d=pred[(pred.model==model)&(pred.run==run)]
        draw_score(axs[0,j],d,events,run,start,stop,thresholds[model],origin)
        axs[0,j].set_title(f'{label} · threshold {thresholds[model]:.2f}',loc='left',fontsize=10)
        c=draw_cues(axs[1,j],d[d.cue],events,run,start,stop,origin)
        n=int(c.in_annotated_freeze.sum())
        axs[1,j].set_title(f'{n} during FoG; {len(c)-n} false cues in view',loc='left',fontsize=9)
        axs[1,j].set_xlabel('Recording time (s)' if time_origin is None else 'Time from annotated onset (s)')
        for ax in axs[:,j]:_style(ax)
    axs[0,1].set_ylabel('')
    fig.supxlabel('Amber = annotated FoG · dashed = trained threshold · hatching = no decision. Cue markers show timestamps, not pulse duration.',fontsize=8.5,color='#596c78')
    return fig


def comparison_thresholds(subject):
    base=pd.read_csv(OUT/'tables/feature_approach_folds.csv')
    ref=base[(base.subject==subject)&(base.decoder=='LDA')&(base.feature_approach=='frequency')].iloc[0]
    quiet=pd.read_csv(OUT/'tables/engineering_fold_parameters.csv').set_index('subject').loc[subject]
    return {'LDA-frequency':float(ref.threshold),'LDA-cue-aware':float(quiet.threshold)}


def make_replay_figure():
    pred=pd.read_parquet(OUT/'out_of_subject_predictions.parquet')
    events=pd.read_csv(OUT/'tables/annotated_events.csv');cues=pd.read_csv(OUT/'tables/cue_log.csv')
    run='S01R01';event=events[events.run==run].iloc[0]
    selected=pred[(pred.run==run)&(pred.model=='LR')&(pred.window_s==4)&(pred.sensors==3)]
    c=cues[(cues.model=='LR')&(cues.window_s==4)&(cues.sensors==3)]
    fold=pd.read_csv(OUT/'tables/fold_parameters_and_costs.csv')
    threshold=fold[(fold.subject=='S01')&(fold.model=='LR')&(fold.window_s==4)&(fold.sensors==3)].threshold.iloc[0]
    raw=np.loadtxt(ROOT/f'dataset/{run}.txt',dtype=np.int32)
    start=max(0,event.onset-10);stop=min(event.offset+10,start+60)
    fig,stats=plot_replay(raw,selected,c,events,run,start,stop,threshold,
        'S01R01 · first annotated event · held-out LR, 4-s window, 3 sensors',time_origin=event.onset)
    for ext in ['png']:fig.savefig(OUT/f'figures/replay.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    (OUT/'replay_view.json').write_text(json.dumps(stats,indent=2))
    view_cues(c,events,run,start,stop).to_csv(OUT/'tables/replay_display_cues.csv',index=False)
    (OUT/'REPLAY_VISUALIZATION.md').write_text(f'''# Reading the replay

The old blue line was a binary state, not a continuous measurement: a value of one meant the model kept predicting freezing. The vertical orange lines were repeated simulated cues, permitted after two positive decisions and the two-second cooldown; they were not additional annotated freezes.

The same fixed first-event example and held-out LR predictions are retained. The displayed interval contains **{stats['cues_during_freezing']} cue during annotated freezing and {stats['false_cues']} false cues outside freezing**. This exposes model error rather than hiding it. A cue is classified by its timestamp in the original half-open event interval; repeated in-event cues do not count as additional detected episodes. These counts apply only to this view, not the whole recording or cohort.

The compact replacement uses three panels: sensor input, score/threshold, and aligned annotation/prediction/cue lanes. Summary cards report annotated/predicted freezing time and cue counts for the displayed interval. Green circles mark in-freeze cues; red crosses mark false cues. Hatching denotes unavailable decisions or annotations outside the experiment. State spans use saved decision coverage, including a value already available at the left edge, and do not bridge quality gaps. Static examples use time relative to the original onset; interactive views retain recording time for navigation.

The classifier, threshold-selection process, persistence, cooldown and benchmark predictions are unchanged. The reference and cue-aware comparison also separates scores from cue markers on dedicated axes. Cues are simulated timestamps and their marker height has no physical amplitude or duration meaning.
''')
    return stats

if __name__=='__main__':print(make_replay_figure())
