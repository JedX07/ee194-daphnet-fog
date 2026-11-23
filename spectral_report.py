"""Signal diagnostics and proposal-constrained method-transfer documentation."""
import json,time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter,sosfilt,sosfilt_zi,periodogram
from threadpoolctl import threadpool_limits
import fog_analysis as fa
from spectral_analysis import run_spectral_analysis,welch_features
from signal_checks import run_signal_checks


def save(fig,name):
    for ext in ['png']:fig.savefig(fa.OUT/f'figures/{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def make_spectral_report():
    summary=run_spectral_analysis()
    if not (fa.OUT/'signal_validation.json').exists():run_signal_checks()
    frame=pd.read_parquet(fa.OUT/'features_4s.parquet')
    checks=json.loads((fa.OUT/'signal_validation.json').read_text())
    design=json.loads((fa.OUT/'spectral_design.json').read_text())
    psd=pd.read_csv(fa.OUT/'tables/training_welch_psd.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for label,color,name in [(0,'#256e94','Non-freezing'),(1,'#bd6135','Freezing')]:
        d=psd[psd.y==label].pivot(index='frequency_hz',columns='subject',values='psd_g2_per_hz')
        mean=10*np.log10(d.mean(axis=1)+1e-12)
        lo=10*np.log10(d.quantile(.25,axis=1)+1e-12);hi=10*np.log10(d.quantile(.75,axis=1)+1e-12)
        axs[0].plot(d.index,mean,color=color,label=name);axs[0].fill_between(d.index,lo,hi,color=color,alpha=.15)
    axs[0].axvspan(.5,3,color='#256e94',alpha=.06);axs[0].axvspan(3,8,color='#bd6135',alpha=.06)
    axs[0].set(xlim=(0,12),ylim=(-50,-12),xlabel='Frequency (Hz)',ylabel='Ankle-vertical PSD [dB(g²/Hz)]',
        title='A  Training-only spectra; S01 excluded')
    axs[0].legend(frameon=False,fontsize=8)
    cols=['ankle_vertical_log_loco','ankle_vertical_log_freeze','ankle_vertical_log_fi']
    corr=frame.loc[frame.subject!='S01',cols].corr()
    im=axs[1].imshow(corr,vmin=-1,vmax=1,cmap='coolwarm')
    axs[1].set(xticks=range(3),yticks=range(3),xticklabels=['log loco','log freeze','log FI'],
        yticklabels=['log loco','log freeze','log FI'],title='B  Exact redundancy is algebraic')
    for i in range(3):
        for j in range(3):axs[1].text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center')
    fig.colorbar(im,ax=axs[1],label='Training Pearson correlation',shrink=.8)
    save(fig,'spectral_diagnostics')
    fig,axs=plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
    variants=['rectangular','nonredundant','welch'];xx=np.arange(3)
    for decoder,offset,color in [('LDA',-.17,'#256e94'),('LR',.17,'#bd6135')]:
        d=summary[summary.decoder==decoder].set_index('variant').loc[variants]
        err=np.stack([d.balanced_accuracy-d.balanced_accuracy_lo,d.balanced_accuracy_hi-d.balanced_accuracy])
        axs[0].bar(xx+offset,d.balanced_accuracy,.3,yerr=err,capsize=3,color=color,label=decoder)
        axs[1].bar(xx+offset,d.pooled_false_cues_per_available_minute,.3,color=color)
    axs[0].set(ylabel='Participant-macro balanced accuracy',ylim=(0,1),title='A  Exploratory spectral parameterizations')
    axs[0].legend(frameon=False)
    axs[1].set(ylabel='Pooled false cues / available min',title='B  Fixed two-vote / 2-s cue controller')
    for ax in axs:ax.set(xticks=xx,xticklabels=['FFT, 27 features','FFT, 18 features','Welch, 27 features'])
    save(fig,'spectral_methods')
    # Fixed example: first original S01R01 event; every spectrum uses past samples.
    events=pd.read_csv(fa.OUT/'tables/annotated_events.csv')
    segments=pd.read_csv(fa.OUT/'tables/valid_blocks.csv')
    event=events[events.run=='S01R01'].iloc[0]
    a=np.loadtxt(fa.ROOT/'dataset/S01R01.txt',dtype=np.int32)
    b=next(b for b in segments[segments.run=='S01R01'].itertuples()
        if a[b.lo,0]/1000<=event.onset<a[b.hi-1,0]/1000)
    x=a[b.lo:b.hi,2]/1000.;sos=butter(4,20,fs=fa.FS,output='sos')
    filtered,_=sosfilt(sos,x,zi=sosfilt_zi(sos)*x[0])
    images=[]
    for seconds in [2,6]:
        n=seconds*fa.FS;times=[];powers=[]
        for end in range(fa.FS+n,len(x)+1,fa.HOP):
            timestamp=a[b.lo+end-1,0]/1000
            if not event.onset-10<=timestamp<=event.offset+10:continue
            f,p=periodogram(filtered[end-n:end],fs=fa.FS,window='hann',detrend='constant',scaling='density')
            keep=f<=12;times.append(timestamp-event.onset);powers.append(10*np.log10(p[keep]+1e-12))
        images.append((seconds,np.asarray(times),f[keep],np.asarray(powers).T))
    vmin,vmax=np.percentile(np.concatenate([p.ravel() for _,_,_,p in images]),[5,95])
    fig,axs=plt.subplots(2,1,figsize=(11,5.7),sharex=True,sharey=True,layout='constrained')
    for ax,(seconds,t,f,p) in zip(axs,images):
        mesh=ax.pcolormesh(t,f,p,cmap='magma',shading='auto',vmin=vmin,vmax=vmax)
        ax.axvline(0,color='cyan',lw=1,label='Annotated onset');ax.axvline(event.offset-event.onset,color='cyan',lw=1,ls='--',label='Annotated end')
        ax.axhline(3,color='white',lw=.7,ls='--');ax.axhline(8,color='white',lw=.7,ls=':')
        ax.set(ylabel='Frequency (Hz)',title=f'{seconds}-s trailing Hann window; bins {1/seconds:.3f} Hz')
    axs[0].legend(loc='upper right',fontsize=7,facecolor='#252525',labelcolor='white',framealpha=.85)
    axs[-1].set_xlabel('Seconds from annotated onset (retrospective illustration)')
    fig.colorbar(mesh,ax=axs,label='PSD [dB(g²/Hz)]',shrink=.85)
    save(fig,'causal_spectrograms')
    # Event alignment is diagnostic only. No extrapolation across unavailable time.
    offsets=np.arange(-6,8.01,.5);curves=[];subjects=[]
    event_values=[]
    for e in events.itertuples():
        d=frame[frame.reference_block==e.block]
        t=d.time.to_numpy();target=e.onset+offsets;ix=np.searchsorted(t,target,side='right')-1
        val=np.full(len(offsets),np.nan);valid=ix>=0
        if len(d):
            j=np.maximum(ix,0);valid &= target-t[j]<d.coverage_s.to_numpy()[j]+1e-9
            val[valid]=d.ankle_vertical_log_fi.to_numpy()[j[valid]]
        event_values.append(val);subjects.append(e.subject)
    event_values=np.asarray(event_values);subjects=np.asarray(subjects)
    for subject in sorted(set(subjects)):
        v=event_values[subjects==subject];count=np.isfinite(v).sum(axis=0)
        curves.append(np.divide(np.nansum(v,axis=0),count,out=np.full(len(offsets),np.nan),where=count>0))
    curves=np.asarray(curves);n=np.isfinite(curves).sum(axis=0)
    mean=np.divide(np.nansum(curves,axis=0),n,out=np.full(len(offsets),np.nan),where=n>0)
    low,high=np.nanquantile(curves,[.25,.75],axis=0)
    pd.DataFrame(dict(offset_s=offsets,mean_log_fi=mean,q25=low,q75=high,
        participants_available=n,events_available=np.isfinite(event_values).sum(axis=0))).to_csv(
            fa.OUT/'tables/onset_aligned_diagnostic.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,3.7),layout='constrained')
    for curve in curves:ax.plot(offsets,curve,color='#a9b9c5',alpha=.55,lw=.8)
    ax.plot(offsets,mean,color='#256e94',lw=2,label='Mean of participant event means')
    ax.fill_between(offsets,low,high,color='#256e94',alpha=.15,label='Across-participant IQR (descriptive)')
    ax.axvline(0,color='#bd6135',ls='--',label='Annotated onset')
    ax.set(xlabel='Seconds from onset',ylabel='Ankle-vertical log₁₀ freeze index',
        title='Retrospective alignment: 237 events, 8 participants; no cross-gap interpolation')
    ax.legend(frameon=False,fontsize=8);save(fig,'onset_aligned_features')
    # Pure feature cost uses the same 500 filtered windows and three repeated passes.
    b0=segments[segments.run=='S01R01'].iloc[0];x=a[int(b0.lo):int(b0.hi),1:10]/1000.
    filt,_=sosfilt(sos,x,axis=0,zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:])
    windows=[filt[end-256:end] for end in range(320,min(len(filt),320+500*32),32)]
    costs=[]
    with threadpool_limits(limits=1):
        for name,fn in [('rectangular',lambda w:fa.feature_vector(w,'frequency')),('welch',lambda w:welch_features(w)[0])]:
            elapsed=[]
            for repeat in range(3):
                start=time.perf_counter()
                for w in windows:fn(w)
                elapsed.append((time.perf_counter()-start)*1000/len(windows))
            costs.append(dict(estimator=name,pure_feature_ms_per_window=float(np.median(elapsed)),
                windows_per_repeat=len(windows),repeats=3,features=27))
    pd.DataFrame(costs).to_csv(fa.OUT/'tables/spectral_feature_costs.csv',index=False)
    write_signal_methods(summary,design,checks)
    sync_manuscript()
    return summary


def write_signal_methods(summary,design,checks):
    row=lambda name:summary[summary.model==name].iloc[0]
    r=row('LDA-rectangular');small=row('LDA-nonredundant');w=row('LDA-welch')
    content=f'''# Signal verification and spectral sensitivity

## Sampling and causal timing checks

The inverse median interval is 62.5 Hz because integer-millisecond timestamps alternate between 15 and 16 ms. Whole-record elapsed-time estimates remain about 64 Hz, with maximum deviation from the nominal 64-Hz clock only **{checks['sampling_clock_max_error_ms']:.3f} ms**. We therefore retain the documented 64-Hz sampling rate and do not resample these already uniform, quantized recordings to 62.5 Hz.

Stateful filtering in chunks of 1, 17, 64 or 127 samples exactly reproduces batch causal filtering in the tested sequence. A future perturbation that introduces invalid samples after sample 1200 leaves all verified pre-sample-1000 features unchanged, including a preceding quality gap. Results are in `signal_validation.json`; sample-clock and filter group-delay tables are supplied. Frequency-specific filter delay is not the entire detector latency. A 4-s model needs about **{checks['first_4s_decision_after_segment_start_s']:.3f} s** after a segment begins before its first decision; during steady operation, decisions update every 0.5 s.

## Exact spectral redundancy and exploratory ablations

For each axis, the implemented log freeze index equals log freeze power minus log locomotor power, with identical numerical floors. The 27 spectral features therefore have only 18 independent linear dimensions; the training-only diagnostic (S01 excluded) confirms rank **{design['observed_training_rank']}**. Removing log freeze power leaves log locomotor power and log FI, from which the dropped feature can be reconstructed. No new predictive information is introduced. Changing coordinates can change regularization, so identical information does not guarantee identical learned scores.

A second sensitivity replaces the 4-s rectangular periodogram with Welch estimates: three overlapping 2-s periodic-Hann subsegments at 50% overlap inside each complete 4-s trailing window. The bands, sensor count, outer decision grid and decoders remain fixed. Bin spacing changes from 0.25 to 0.5 Hz; this is a comparison of estimator configurations, not an isolated proof that tapering alone caused any change. The historical published detector is untouched.

LDA macro balanced accuracy is **{r.balanced_accuracy:.3f}** for the original rectangular features, **{small.balanced_accuracy:.3f}** for the 18-feature representation and **{w.balanced_accuracy:.3f}** for Welch. LR results, cue burden, paired conditional participant intervals and model sizes are also saved. There is no unambiguous overall gain, and the existing primary and cue-aware models are retained. These comparisons were added after the earlier results and are explicitly exploratory; selecting the highest outer score would require new validation.

## Diagnostic figures and limits

- `spectral_diagnostics`: PSD contrast and correlation use training participants only, excluding S01; PSD classes use the shared participants with pure windows in both classes. Shading describes across-participant variability.
- `causal_spectrograms`: a fixed S01 example illustrates 2-s versus 6-s trailing windows. Every spectrum is timestamped at its final available sample. Shared color limits are a visualization choice, not a trained normalization.
- `onset_aligned_features`: all 237 events are aligned for descriptive analysis, averaged within each of eight participants before averaging across people. Only available past decision values are carried up to the next update/segment boundary. Gaps remain unavailable. Positive offsets can occur after an event ends, and nearby freezes can contaminate a pre-onset baseline. This plot cannot establish prediction of future freezing and never supplies model inputs.
- `spectral_methods`: nested participant-separated comparisons and the fixed two-vote/two-second cue controller. All original events remain in scoring.

The clinical/dataset limitations are unchanged: ten laboratory participants, no independent external cohort or measured effect of cueing. The analyses evaluate the same current-state detection and simulated cueing system.

## References

Bächlin et al., IEEE TITB 14(2):436–446 (2010); Daphnet DOI 10.24432/C56K78. Implementation references: [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) and [causal SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html).
'''
    (fa.OUT/'SIGNAL_METHODS.md').write_text(content)


def sync_manuscript():
    import re
    path=fa.OUT/'MANUSCRIPT.md';source=fa.OUT/'SIGNAL_METHODS.md'
    if not path.exists() or not source.exists():return
    main=re.sub(r'\n<!-- SIGNAL_METHODS_START -->.*?<!-- SIGNAL_METHODS_END -->\n?','',path.read_text(),flags=re.S)
    body=source.read_text().replace('# Signal verification and spectral sensitivity',
        '## Supplement: signal-method checks and spectral sensitivity',1)
    path.write_text(main+'\n\n<!-- SIGNAL_METHODS_START -->\n'+body+'\n<!-- SIGNAL_METHODS_END -->\n')

if __name__=='__main__':make_spectral_report()
