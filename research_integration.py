"""Opening problem/data figures from original signals, annotations and audits."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
BLUE, ORANGE = '#256e94', '#bd6135'
HEATMAP_CAPTION = ('Panel A: held-out balanced accuracy, (sensitivity + specificity)/2, for eight participants with both classes. '
    'Panel B: specificity for S04 and S10, who have no recorded freezes; their sensitivity and ROC-AUC are undefined. '
    'Each panel uses its own correctly named colorbar. All columns use 4-s windows, three sensors and matched decision grids. '
    'Source: feature_approach_subject_metrics.csv.')


def save(fig, name):
    (OUT / 'figures').mkdir(exist_ok=True)
    for ext in ['png']:
        fig.savefig(OUT / f'figures/{name}.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_midpoint_evidence():
    """Keep the integration API; the opening describes only problem and data."""
    audit = pd.read_csv(OUT / 'tables/recording_audit.csv')
    events = pd.read_csv(OUT / 'tables/annotated_events.csv')
    cohort = audit.groupby('subject')[['annotated_minutes', 'freeze_minutes']].sum()
    total, freeze = audit.annotated_minutes.sum(), audit.freeze_minutes.sum()
    first = events.sort_values(['run', 'onset']).iloc[0]
    raw = np.loadtxt(ROOT / f'dataset/{first.run}.txt', dtype=np.int32)
    time = raw[:, 0] / 1000
    view = (time >= first.onset-8) & (time <= first.onset+12)
    sample, times = raw[view], time[view]-first.onset
    assert len(sample) > 0 and (sample[:, -1] == 2).any()
    def spans(label):
        edges = np.diff(np.r_[False, sample[:, -1] == label, False].astype(int))
        return [(times[lo], times[hi-1]+1/64)
                for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42}):
        fig, axs = plt.subplots(3, 1, figsize=(10.8, 3.9), sharex=True, layout='constrained')
        for ax, name, col in zip(axs, ['Ankle', 'Thigh', 'Trunk'], [2, 5, 8]):
            ax.plot(times, sample[:, col]/1000, color=BLUE, lw=.7)
            for lo, hi in spans(2):
                ax.axvspan(lo, hi, color=ORANGE, alpha=.22, lw=0)
            for lo, hi in spans(0):
                ax.axvspan(lo, hi, color='.7', alpha=.25, lw=0)
            ax.axvline(0, color=ORANGE, ls='--', lw=.8)
            ax.set(ylabel=f'{name}\nVertical (g)', xlim=(-8, 12))
            ax.grid(axis='y', color='.9', lw=.5)
        axs[0].set_title('Recorded movement around an annotated freeze: '+first.run, loc='left')
        axs[0].legend(handles=[Patch(facecolor=ORANGE, alpha=.22, label='Annotated freezing')],
                      frameon=False, loc='upper right', fontsize=8)
        axs[-1].set_xlabel('Time relative to the first annotated freeze onset (s)')
        save(fig, 'problem_signal')
        fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), layout='constrained',
                                gridspec_kw={'width_ratios': [1.6, 1, 1]})
        x = np.arange(len(cohort))
        nonfreeze = cohort.annotated_minutes-cohort.freeze_minutes
        axs[0].bar(x, nonfreeze, color=BLUE, label='Non-freezing')
        axs[0].bar(x, cohort.freeze_minutes, bottom=nonfreeze, color=ORANGE, label='Freezing')
        axs[0].set(xticks=x, xticklabels=cohort.index, ylabel='Annotated time (min)',
                   title='A  Exposure by participant', ylim=(0, cohort.annotated_minutes.max()*1.22))
        axs[0].tick_params(axis='x', rotation=45, labelsize=8)
        axs[0].legend(frameon=False, fontsize=8)
        values = [100*(total-freeze)/total, 100*freeze/total]
        bars = axs[1].bar([0, 1], values, color=[BLUE, ORANGE], width=.6)
        for bar, value in zip(bars, values):
            axs[1].text(bar.get_x()+bar.get_width()/2, value+2, f'{value:.1f}%', ha='center')
        axs[1].set(xticks=[0, 1], xticklabels=['Non-freezing', 'Freezing'], ylim=(0, 105),
                   ylabel='Share of annotated time (%)', title='B  Class imbalance')
        axs[1].tick_params(axis='x', labelsize=8)
        counts, _ = np.histogram(events.duration, bins=[0, 2, 5, 10, np.inf])
        bars = axs[2].bar(range(4), counts, color=ORANGE, width=.65)
        for bar, value in zip(bars, counts):
            axs[2].text(bar.get_x()+bar.get_width()/2, value+1, str(value), ha='center', fontsize=9)
        axs[2].set(xticks=range(4), xticklabels=['<2', '2–<5', '5–<10', '≥10'],
                   xlabel='Freeze duration (s)', ylabel='Annotated episodes',
                   title='C  Episode duration', ylim=(0, counts.max()*1.18))
        for ax in axs:
            ax.grid(axis='y', color='.9', lw=.6)
            ax.set_axisbelow(True)
        save(fig, 'dataset_overview')
    return {
        'intro': 'This study examines freezing of gait, a temporary inability to continue walking, in people with Parkinson’s disease. The project asks '
            'whether ankle, thigh and trunk accelerometers can identify an ongoing annotated freeze '
            'in an unseen participant and support a simulated assistance cue. The opening figures '
            'show the measured signals and the composition of the data used to study that question. '
            'The classification target is freezing versus non-freezing movement in this Parkinson’s disease cohort.',
        'caption1': 'Figure 1. Raw vertical acceleration from the three sensors, in g, around the '
            f'first annotated freeze in {first.run}. Time zero is the original annotation onset; '
            'orange shading marks every freeze-labelled interval in the view. The fixed first-event '
            'example is selected by recording and time, independently of detector performance. '
            'Signals retain gravity and have not been filtered. Source: original dataset text file; '
            '1 g = 1,000 mg.',
        'findings': 'The annotations identify the movement state the detector must recognize from '
            'sensor measurements. Signals differ across body locations, and their appearance alone '
            'does not establish a reliable freeze detector. This short example explains the input '
            'and target; it is not a representative sample of every participant or episode.',
        'caption2': f'Figure 2. Dataset composition across all {len(audit)} recordings and '
            f'{len(cohort)} participants. A: Non-freezing and freezing exposure are stacked, so each '
            'bar totals that participant’s annotated experiment time. B: Time-weighted label '
            'proportions; label 0 (outside experiment) is excluded. C: Original contiguous '
            f'freeze episodes grouped by duration (n={len(events)}); all events are included before '
            'quality exclusions or window warmup. Sources: recording_audit.csv and annotated_events.csv.',
        'interpretation': f'The recordings contain {total:.2f} annotated minutes, including '
            f'{freeze:.2f} freezing minutes ({100*freeze/total:.1f}%) and {len(events)} freeze episodes. '
            f'Always assigning the non-freezing label would be correct for {100*(total-freeze)/total:.1f}% '
            'of annotated sample time while detecting no freezes, which motivates balanced accuracy '
            'and separate sensitivity measures. S04 and S10 have no annotated freezes; their '
            'recordings remain useful for assessing false alarms. Unequal participant exposure and '
            'short episodes motivate participant-separated evaluation and explicit timing analysis.'
    }




def make_project_story():
    """Render the midpoint-style charts from the current held-out results."""
    audit = pd.read_csv(OUT / 'tables/recording_audit.csv')
    cohort = audit.groupby('subject')[['annotated_minutes', 'freeze_minutes']].sum()
    scores = pd.read_csv(OUT / 'tables/feature_approach_subject_metrics.csv')
    columns = [f'{decoder}-{domain}' for domain in ['time', 'frequency', 'combined']
               for decoder in ['LDA', 'LR']]
    matrix = scores.pivot(index='subject', columns='model', values='balanced_accuracy')[columns]
    negative_only = cohort.index[cohort.freeze_minutes == 0]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, ax = plt.subplots(figsize=(10, 5.6), layout='constrained')
        nonfreeze = cohort.annotated_minutes - cohort.freeze_minutes
        ax.barh(cohort.index, nonfreeze, color='#c8dfe9', label='Non-freezing')
        ax.barh(cohort.index, cohort.freeze_minutes, left=nonfreeze,
                color='#af6026', label='Freezing')
        ax.invert_yaxis()
        ax.set(xlabel='Annotated time (minutes)', ylabel='Participant',
               title='Dataset composition varies across participants')
        ax.legend(frameon=False, loc='lower right')
        save(fig, 'participant_composition')
        fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout='constrained',
                                 gridspec_kw={'height_ratios': [8, 2]})
        for ax, members, metric, title in [
            (axes[0], matrix.index.difference(negative_only), 'Balanced accuracy (%)',
             'A  Balanced accuracy — participants with both classes'),
            (axes[1], negative_only, 'Specificity (%)',
             'B  Specificity — participants with no recorded freezing')]:
            values = matrix.loc[members].to_numpy() * 100
            im = ax.imshow(values, cmap='YlGnBu', vmin=0, vmax=100, aspect='auto')
            ax.set(xticks=range(len(columns)), xticklabels=columns,
                   yticks=range(len(members)), yticklabels=members, title=title)
            plt.setp(ax.get_xticklabels(), rotation=25, ha='right')
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    ax.text(j, i, f'{values[i,j]:.0f}', ha='center', va='center',
                            color='white' if values[i,j] >= 65 else '#233240')
            fig.colorbar(im, ax=ax, shrink=.85, label=metric)
        save(fig, 'decoder_heatmap')
    summary = pd.read_csv(OUT / 'tables/feature_approach_summary.csv').set_index('model')
    baseline = pd.read_csv(OUT / 'tables/summary.csv').query("model == 'FI-fixed'").iloc[0]
    operating = pd.read_csv(OUT / 'tables/engineering_summary.csv').query("condition == 'original'").set_index('model')
    reference, cue_aware = operating.loc['LDA-frequency'], operating.loc['LDA-cue-aware']
    def result(model):
        r = summary.loc[model]
        return (f'{r.balanced_accuracy:.1%} balanced accuracy '
                f'(95% participant-bootstrap interval {r.balanced_accuracy_lo:.1%}–{r.balanced_accuracy_hi:.1%})')
    return {
        'decoders': '## Decoders used and why\n\n'
            '**Linear discriminant analysis (LDA)** learns a linear separation using class means and a shared covariance estimate. '
            'Shrinkage stabilizes that estimate when features are correlated. It is a compact, fast reference for a small participant cohort.\n\n'
            '**Logistic regression (LR)** directly models the freezing probability with a linear score. '
            'L2 regularization controls coefficient size, and balanced class weights address the unequal numbers of freezing and non-freezing windows. '
            'It offers a second inexpensive linear decoder with different statistical assumptions. Both use training-only standardization and nested participant-separated tuning. '
            'Their scores are not established as calibrated clinical probabilities.\n\n'
            '**Historical freeze-index (FI) detector:** a fixed ankle-vertical spectral power-ratio threshold provides a transparent reference to the supplied detector core. '
            'It does not learn from this cohort; differences in preprocessing and scoring prevent claiming reproduction of the publication’s headline results.\n\n'
            'LDA and LR are each tested with time-only, frequency-only and combined features at 4 s with all three sensors. '
            'The cue-aware extension keeps spectral LDA and changes training-only selection of its threshold, persistence and cooldown; it is not a third learned decoder.',
        'results': '## Feature representation and decoder performance\n\n'
            'The heatmap summarizes held-out participants, not training accuracy. Each column uses the same 4-s window, three sensors and 0.5-s hop. '
            'Panel A shows balanced accuracy, defined as (sensitivity + specificity)/2, for the eight participants with both classes. '
            'Panel B shows specificity separately for S04 and S10, who have no annotated freezes. Their freezing sensitivity and ROC-AUC are undefined. '
            'Each panel’s title and colorbar name the same metric.\n\n'
            f'**LDA:** time-only {result("LDA-time")}; frequency-only {result("LDA-frequency")}; '
            f'combined {result("LDA-combined")}.\n\n'
            f'**LR:** time-only {result("LR-time")}; frequency-only {result("LR-frequency")}; '
            f'combined {result("LR-combined")}.\n\n'
            'Frequency features give higher observed mean scores than amplitude/variance alone. Combining the domains gives little additional benefit in this comparison. '
            'The overlapping intervals and exploratory comparisons do not establish a superior decoder. All participant rows contribute equally to the mean; '
            'freezing sensitivity is undefined for the two negative-only participants.\n\n'
            f'The fixed FI reference reached {baseline.balanced_accuracy:.1%} participant-macro balanced accuracy, '
            f'{baseline.event_sensitivity:.1%} macro event sensitivity and {baseline.false_cues_per_available_minute:.2f} macro false cues per available minute. '
            'Its single-sensor input and different preprocessing limit direct interpretation against three-sensor learned models.\n\n'
            f'For spectral LDA, cue-aware tuning changed macro false cues from {reference.false_cues_per_available_minute:.2f} '
            f'to {cue_aware.false_cues_per_available_minute:.2f} per available minute, while macro event sensitivity changed from '
            f'{reference.event_sensitivity:.1%} to {cue_aware.event_sensitivity:.1%}. These are two operating points of LDA, not separate decoder families.',
        'challenges': '## Challenges\n\n'
            '- **Participant differences and limited data:** ten laboratory participants vary in exposure and movement patterns; strong scores on one participant do not establish daily-living generalization.\n'
            '- **Class imbalance:** freezing is only 9.7% of annotated time. Always predicting non-freezing would look accurate while missing every freeze; balanced accuracy, sensitivity and cue burden must be read together.\n'
            '- **Sensor reliability:** zero-vector dropouts and amplitude artifacts remove usable intervals. Quality gates, settling and complete-window requirements reduce availability; missing decisions cannot be counted as correct negatives.\n'
            '- **Timing and short episodes:** causal filtering, trailing windows and persistence delay cues; some episodes end before detection. Annotation-boundary uncertainty also affects strict onset scoring.\n'
            '- **Nuisance cues versus missed freezes:** classification-tuned thresholds can trigger frequent false cues. Cue-aware tuning reduces burden at a cost in event sensitivity; detection latency is conditional on events actually detected.\n'
            '- **Scope of evidence:** retrospective simulated cues do not measure assistance benefit, calibrated probabilities or performance on wearable hardware.',
        'future': '## Future work\n\n'
            '1. Freeze the feature set, decoder and cue policy, then test on an independent cohort in daily living; report participant variation, decision coverage and all original events.\n'
            '2. Define acceptable false-cue burden and delay with intended users, and evaluate calibration and operating points using training/validation data.\n'
            '3. Extend rotation, gain and outage tests; validate sensor-specific quality masks and any proposed missing-sensor fallback before deploying a reduced-sensor device.\n'
            '4. Study short-event misses and annotation uncertainty, and benchmark streaming latency, memory, energy and inference on the intended wearable.\n'
            '5. After technical validation, conduct an appropriately approved prospective study to test whether delivered cues improve walking and usability.'
    }




def make_feedback_evidence():
    """Expose sensor ablations and discrimination metrics from saved outer-test scores."""
    from sklearn.metrics import roc_curve, roc_auc_score
    summary = pd.read_csv(OUT/'tables/summary.csv')
    primary = summary.query("window_s == 4 and model in ['LDA','LR']").copy()
    primary['sensor_subset'] = primary.sensors.map({1: 'Ankle', 2: 'Ankle + thigh', 3: 'Ankle + thigh + trunk'})
    primary.to_csv(OUT/'tables/sensor_subset_metrics.csv', index=False)
    predictions = pd.read_parquet(OUT/'out_of_subject_predictions.parquet')
    predictions = predictions.query("window_s == 4 and sensors == 3 and model in ['LDA','LR']")
    grid = np.linspace(0, 1, 501)
    curves = []
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False}):
        fig, ax = plt.subplots(figsize=(7.8, 5.2), layout='constrained')
        for family, color in [('LDA', BLUE), ('LR', ORANGE)]:
            tprs, aucs = [], []
            for subject, d in predictions[predictions.model == family].groupby('subject'):
                if d.y.nunique() != 2:
                    continue
                fpr, tpr, _ = roc_curve(d.y, d.probability)
                tprs.append(np.interp(grid, fpr, tpr))
                aucs.append(roc_auc_score(d.y, d.probability))
            r = primary.query('model == @family and sensors == 3').iloc[0]
            assert len(aucs) == 8 and np.isclose(np.mean(aucs), r.roc_auc, atol=1e-12)
            mean = np.mean(tprs, axis=0)
            ax.plot(grid, mean, color=color, lw=2,
                label=f'{family}: macro ROC-AUC {r.roc_auc:.3f} [{r.roc_auc_lo:.3f}, {r.roc_auc_hi:.3f}]')
            curves.extend(dict(decoder=family, false_positive_rate=x, mean_sensitivity=y,
                eligible_participants=len(aucs)) for x,y in zip(grid, mean))
        ax.plot([0,1],[0,1],ls='--',color='.6',lw=1,label='Chance ranking')
        ax.set(xlim=(0,1), ylim=(0,1.02), xlabel='False-positive rate (1 − specificity)',
               ylabel='Sensitivity', title='Primary classifiers: held-out ROC curves')
        ax.legend(frameon=False,loc='lower right',fontsize=8)
        save(fig,'classifier_roc')
        fig, axes = plt.subplots(1,2,figsize=(10.8,3.9),layout='constrained')
        for family, color, offset in [('LDA',BLUE,-.025),('LR',ORANGE,.025)]:
            d = primary[primary.model == family].sort_values('sensors')
            for ax, metric, title in zip(axes,['roc_auc','event_sensitivity'],
                    ['A  Classification: participant-macro ROC-AUC','B  Cueing: participant-macro event sensitivity']):
                errors = np.stack([d[metric]-d[metric+'_lo'], d[metric+'_hi']-d[metric]])
                ax.errorbar(np.arange(3)+offset,d[metric],yerr=errors,color=color,
                    marker='o',capsize=3,label=family)
                ax.set(xticks=range(3),xticklabels=['Ankle','Ankle + thigh','All three'],
                    ylim=(.5,1),ylabel='ROC-AUC' if metric=='roc_auc' else 'Fraction of original events detected',title=title)
                ax.legend(frameon=False);ax.grid(axis='y',color='.9')
        save(fig,'sensor_subsets')
    pd.DataFrame(curves).to_csv(OUT/'tables/classifier_roc_curves.csv',index=False)
    features = pd.read_csv(OUT/'tables/feature_approach_summary.csv')
    headers = ['Decoder / features','ROC-AUC [95% interval]','Average precision','F1','Sensitivity','Specificity']
    rows = []
    for r in features.itertuples():
        rows.append([r.model, f'{r.roc_auc:.3f} [{r.roc_auc_lo:.3f}, {r.roc_auc_hi:.3f}]',
            f'{r.average_precision:.3f}',f'{r.f1:.3f}',f'{r.sensitivity:.3f}',f'{r.specificity:.3f}'])
    table = '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'
    table += '\n'.join('| '+' | '.join(row)+' |' for row in rows)
    return {
        'sensors': '## Sensor contribution and redundancy\n\n'
            'The dataset contains **three triaxial accelerometers**, attached to the **ankle, thigh and trunk**: nine acceleration channels, not nine separate sensors. '
            'The existing combined-feature study evaluates ankle alone, ankle + thigh, and all three at 2-, 4- and 6-s windows. '
            'The comparison below holds the window at 4 s and uses nested participant-separated fitting for each subset.\n\n'
            'For LDA, mean ROC-AUC is **0.887 → 0.902 → 0.901** as sensors are added; LR gives **0.887 → 0.904 → 0.897**. '
            'Reported macro balanced accuracies are LDA **80.6% → 83.2% → 83.1%** and LR **82.4% → 84.0% → 82.0%**. '
            'Those balanced-accuracy summaries retain the existing available-class convention: S04 and S10 contribute specificity alone. '
            'ROC-AUC and event sensitivity exclude those two participants because the required positive class/events are absent.\n\n'
            'Ankle-only models already discriminate freezing; adding the thigh raises the observed mean discrimination. '
            'The trunk provides no clear additional gain in these nested comparisons. This is evidence of diminishing incremental value, **not proof that any sensor is redundant or unnecessary**. '
            'Intervals reflect substantial participant uncertainty. Thigh alone, trunk alone, and ankle + trunk have not been evaluated, so this study does not identify a unique minimal sensor set. '
            'All subsets share the three-sensor quality mask, which prevents attributing availability gains to sensor removal. '
            'A subsequent study should evaluate all seven nonempty subsets, select the subset inside training folds, and validate the locked choice independently.',
        'auc': '## ROC-AUC and complementary classification metrics\n\n'
            'ROC-AUC measures score ranking across decision thresholds; balanced accuracy evaluates a selected operating threshold. '
            'For the primary combined-feature, 4-s, three-sensor classifiers, participant-macro ROC-AUC is '
            '**0.901 [0.851, 0.935] for LDA** and **0.897 [0.844, 0.934] for LR** (95% participant-bootstrap intervals). '
            'AUC is computed from continuous held-out scores separately for each eligible participant, then averaged over eight participants. '
            'S04 and S10 are excluded from AUC because they contain only non-freezing observations; they remain in specificity, false-cue and coverage reporting.\n\n'
            'The ROC plot averages interpolated participant curves with equal participant weights. Its legend reports the mean of the original participant AUCs, '
            'rather than the area under the interpolated mean curve. No outer-test labels select model settings. '
            'Intervals condition on fitted models and do not account for model-refitting uncertainty.\n\n'
            'Average precision summarizes precision–recall behavior and is useful alongside ROC-AUC because freezing is rare; it is not a trapezoidal PR-AUC. '
            'F1 combines precision and sensitivity at the selected threshold. These window-level metrics do not replace event sensitivity, latency, false-cue burden or availability. '
            'The six-setting table uses feature-comparison bootstrap intervals; the primary ROC legend uses the primary study intervals. '
            'Combined-feature point estimates agree; interval endpoints can differ slightly because the saved bootstrap draws differ.',
        'metrics_table': table,
        'metrics_headers': headers,
        'metrics_rows': rows,
        'roc_caption': 'Participant-mean ROC curves for primary combined-feature LDA and LR (4 s, three sensors). '
            'Eight participants with both classes receive equal weight. Legends show macro AUC and conditional 95% participant-bootstrap intervals. '
            'Source: out_of_subject_predictions.parquet and summary.csv.',
        'sensor_caption': 'Nested sensor-subset comparison at 4 s with combined features. Points are participant-macro outcomes; bars are 95% conditional participant-bootstrap intervals. '
            'All three means ankle + thigh + trunk. ROC-AUC and event sensitivity use eight eligible participants. '
            'All subsets share the three-sensor quality mask. Source: summary.csv.'
    }


def generalization_note():
    """Map the original proposal feedback to tested evidence and open gaps."""
    return ('## Generalization across participants and sensor reapplication\n\n'
        '**Original proposal feedback.** Evaluate whether the algorithm generalizes across people and across sensor removal/reapplication, including exact placement and the gravitational vector.\n\n'
        '**Across participants.** Each outer test fold holds out one complete participant, with all their recordings excluded from scaling, fitting and inner tuning. '
        'This evaluates transfer to unseen participants within this ten-person laboratory cohort. It does not establish transfer to an independent cohort, daily living or different acquisition protocols.\n\n'
        '**Across sensor applications.** Frozen-model stress tests evaluate a defined 30° coordinate rotation, +10% gain and a trunk outage. '
        'The implemented rotation mixes x/z and leaves the designated vertical y axis unchanged. For gravity aligned with y, the vector is unchanged; '
        'arbitrary pitch/roll changes in gravitational projection are not tested. Physical displacement can also change the measured movement and attachment artifacts, '
        'which a coordinate rotation does not reproduce. Simulated outage tests missing input, not removal followed by reattachment. '
        'For the cue-aware system, macro event sensitivity is 65.1% on original inputs, 64.0% under the defined rotation and 52.0% under trunk outage; '
        'outage reduces pooled decision coverage from 93.8% to 76.8%. These results support only the specified perturbations.\n\n'
        '**Required validation.** Collect repeated sessions after independently removing and reattaching each sensor, recording attachment location and orientation. '
        'Test frozen models on held-out participants and held-out reattachment sessions. Extend simulation to independent three-dimensional rotations, including pitch and roll, '
        'while separating rotation from physical placement changes. Compare orientation-resistant vector-magnitude features and training-only gravity alignment/rotation augmentation '
        'under the same nested protocol; these are proposed methods, not demonstrated improvements. Report participant/session ROC-AUC, event sensitivity, false cues, latency and availability. '
        'Any session calibration must use a predefined procedure without test outcome labels.')


def research_abstract():
    """Concise structured abstract, generated from saved evaluation tables."""
    s = pd.read_csv(OUT/'tables/summary.csv')
    a = s.query("model == 'LDA' and window_s == 4 and sensors == 3").iloc[0]
    b = s.query("model == 'LR' and window_s == 4 and sensors == 3").iloc[0]
    return (
        '**Objective.** Evaluate whether wearable acceleration can identify ongoing freezing of gait in an unseen participant with Parkinson’s disease and support simulated assistance cues.\n\n'
        '**Methods.** Seventeen Daphnet recordings from ten participants with Parkinson’s disease were analyzed using quality-gated, causally filtered ankle, thigh and trunk acceleration. '
        'LDA and L2-regularized logistic regression were evaluated with nested participant-separated validation. Time, frequency and combined features, '
        'a fixed freeze-index reference, cue-aware controller selection and defined sensor stresses were studied. Intervals resample participants conditional on the fitted models.\n\n'
        f'**Results.** The data contain 297.09 annotated minutes and 237 freeze episodes; freezing occupies 9.7% of annotated time. '
        f'For the primary combined-feature, 4-s, three-sensor comparison, LDA achieved {a.balanced_accuracy:.1%} balanced accuracy '
        f'(95% interval {a.balanced_accuracy_lo:.1%}–{a.balanced_accuracy_hi:.1%}) and LR {b.balanced_accuracy:.1%} '
        f'({b.balanced_accuracy_lo:.1%}–{b.balanced_accuracy_hi:.1%}). '
        'The paired comparison did not establish a clear decoder advantage. Frequency-only LDA reached 83.7% in the exploratory feature comparison. '
        'Cue-aware spectral-LDA tuning reduced macro false cues from 4.14 to 1.69 per available minute while reducing macro event sensitivity from 79.2% to 65.1%.\n\n'
        '**Conclusion.** Recognition accuracy, cue burden, missed events and availability must be evaluated jointly. '
        'The retrospective laboratory study does not establish clinical benefit or generalization to daily living.')


def sync_manuscript():
    """Format the manuscript in scientific order after each report regeneration."""
    import re
    path = OUT / 'MANUSCRIPT.md'
    text = path.read_text()
    text = re.sub(r'^# .+', '# Wearable Accelerometer Detection of Freezing of Gait in Parkinson’s Disease', text, count=1)
    text = text.replace('Freezing of gait motivates systems', 'Freezing of gait in Parkinson’s disease motivates systems')
    for marker in ['MIDPOINT', 'PROJECT_STORY', 'RESEARCH_METHODS', 'RESEARCH_RESULTS', 'RESEARCH_DISCUSSION', 'RESEARCH_FEEDBACK']:
        text = re.sub(r'\n<!-- '+marker+r'_START -->.*?<!-- '+marker+r'_END -->\n?', '', text, flags=re.S)
    text = re.sub(r'## Abstract\n.*?(?=\n## 1\. Introduction)', '## Abstract\n\n'+research_abstract()+'\n', text, flags=re.S)
    c, story = make_midpoint_evidence(), make_project_story()
    def block(marker, content):
        return '\n<!-- '+marker+'_START -->\n'+content+'\n<!-- '+marker+'_END -->\n'
    opening = ('### 1.1 Research problem and measured signals\n\n'+c['intro']+
        '\n\n![Figure 1. Recorded signals](figures/problem_signal.png)\n\n'+c['caption1'].replace('Figure D1.', 'Figure 1.')+
        '\n\n### 1.2 Cohort composition\n\n![Figure 2. Participant composition](figures/participant_composition.png)\n\n'
        'Figure 2. Annotated non-freezing and freezing minutes by participant, before quality exclusions; label 0 is excluded. '
        'Source: recording_audit.csv. S04 and S10 have no annotated freezes.\n\n'+c['interpretation'])
    text = text.replace('\n## 2. Materials and methods', block('MIDPOINT', opening)+'\n## 2. Materials and methods', 1)
    methods = story['decoders'].replace('## Decoders used and why', '### 2.2a Decoder selection and rationale')
    text = re.sub(r'\n### 2\.\d+ Estimation', lambda m: block('RESEARCH_METHODS', methods)+m[0], text, count=1)
    results = (story['results'].replace('## Feature representation and decoder performance', '### 3.1 Feature representation and decoder comparison')+
        '\n\n![Figure 3. Participant-level decoder comparison](figures/decoder_heatmap.png)\n\n'
        'Figure 3. '+HEATMAP_CAPTION+'\n\n### 3.2 Primary combined-feature comparison\n')
    text = text.replace('\n## 3. Results', '\n## 3. Results\n'+block('RESEARCH_RESULTS', results), 1)
    feedback = make_feedback_evidence()
    section = feedback['auc'].replace('## ROC-AUC and complementary classification metrics','### 3.3 ROC-AUC and complementary classification metrics')
    section += '\n\n![Primary classifier ROC curves](figures/classifier_roc.png)\n\nFigure 4. '+feedback['roc_caption']
    section += '\n\n'+feedback['metrics_table']+'\n\n'
    section += feedback['sensors'].replace('## Sensor contribution and redundancy','### 3.4 Sensor contribution and redundancy')
    section += '\n\n![Sensor-subset comparison](figures/sensor_subsets.png)\n\nFigure 5. '+feedback['sensor_caption']
    text = text.replace('\n## 4. Discussion',block('RESEARCH_FEEDBACK',section)+'\n## 4. Discussion',1)
    text = re.sub(r'Figure 1: participant exposure.*?(?=\n\n)',
        'Additional window/sensor ablations, replay, participant outcomes and event distributions are retained in analysis/figures. Full per-subject counts, selected fold parameters and compute costs accompany the manuscript.', text, flags=re.S)
    discussion = generalization_note().replace('## Generalization across participants and sensor reapplication', '### 4.1 Generalization across participants and sensor reapplication')
    discussion += '\n\n'+story['challenges'].replace('## Challenges', '### 4.2 Methodological challenges and limitations')
    discussion += '\n\n'+story['future'].replace('## Future work', '### 4.3 Future work')
    text = text.replace('\n## 5. Conclusion', block('RESEARCH_DISCUSSION', discussion)+'\n## 5. Conclusion', 1)
    text = text.replace('Detailed event and cue outcomes follow later in the notebook.', 'Event and cue outcomes are reported below.')
    text = text.replace('## Supplement: cue-aware engineering study and sensor stress tests', '## Appendix A. Cue-aware controller selection and sensor stress tests')
    text = text.replace('## Supplement: signal-method checks and spectral sensitivity', '## Appendix B. Signal-method verification and spectral sensitivity')
    # Supplement subsections use a distinct hierarchy from the main text.
    for prefix in ['ENGINEERING', 'SIGNAL_METHODS']:
        pattern = r'(<!-- '+prefix+r'_START -->)(.*?)(<!-- '+prefix+r'_END -->)'
        def nested(match):
            body = match[2]
            body = re.sub(r'^## (?!Appendix)(.+)$', r'### \1', body, flags=re.M)
            return match[1]+body+match[3]
        text = re.sub(pattern, nested, text, flags=re.S)
    text = text.replace('| model | sensors | balanced_accuracy | sensitivity | precision | event_sensitivity | false_cues_per_available_minute | median_latency_s |',
        '| Decoder | Sensors | Balanced accuracy | Sensitivity | Precision | Event sensitivity | False cues / available min | Conditional latency (s) |')
    method_number = 0
    def method_heading(match):
        nonlocal method_number
        method_number += 1
        return f'### 2.{method_number} '+match[1]
    text = re.sub(r'^### 2\.[\da-z]+ (.+)$', method_heading, text, flags=re.M)
    text = re.sub(r'\n{3,}', '\n\n', text)
    path.write_text(text.rstrip()+'\n')
