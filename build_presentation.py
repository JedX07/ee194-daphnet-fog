"""Create an editable scientific presentation, PDF deck and speaker notes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from pypdf import PdfReader
from PIL import Image as PILImage
from fog_analysis import ROOT,OUT

BLUE='#256e94';ORANGE='#bd6135';INK='#233240'


def make_presentation():
    dest=OUT/'presentation';dest.mkdir(exist_ok=True)
    summary=pd.read_csv(OUT/'tables/engineering_summary.csv')
    original=summary[summary.condition=='original'].set_index('model')
    r=original.loc['LDA-frequency'];q=original.loc['LDA-cue-aware']
    reduction=1-q.false_cues_per_available_minute/r.false_cues_per_available_minute
    drop=summary[(summary.condition=='trunk_dropout_20pct')&(summary.model=='LDA-cue-aware')].iloc[0]
    folds=pd.read_csv(OUT/'tables/engineering_fold_parameters.csv')
    import json
    first=folds[folds.subject=='S01'].iloc[0]
    subjects=['S%02d'%i for i in range(1,11)]
    fig,ax=plt.subplots(figsize=(12,3.4),layout='constrained');ax.axis('off')
    splits=json.loads(first.inner_splits)
    for j,s in enumerate(subjects):
        ax.text(j+.5,3.6,s,ha='center',va='center',fontsize=12,
            bbox=dict(boxstyle='round,pad=.5',facecolor=ORANGE if s=='S01' else '#c6dce5',edgecolor='white'))
    ax.text(-.5,3.6,'Outer fold',ha='right',va='center',fontsize=12)
    for i,split in enumerate(splits):
        for j,s in enumerate(subjects):
            if s=='S01': label='held out';color='#f0e4de'
            elif s in split['validation']:label='validate';color='#8bb6ca'
            else:label='train';color='#dce4e8'
            ax.text(j+.5,2.6-i*.8,label,ha='center',va='center',fontsize=9,
                bbox=dict(boxstyle='round,pad=.35',facecolor=color,edgecolor='white'))
        ax.text(-.5,2.6-i*.8,f'Inner {i+1}',ha='right',va='center',fontsize=12)
    ax.text(4.5,.05,'Only inner predictions select parameters; S01 supplies no tuning labels. Repeat for all ten participants.',ha='center',fontsize=12)
    ax.set(xlim=(-1.4,10.5),ylim=(-.2,4.2));fig.savefig(dest/'validation_design.png',dpi=190,bbox_inches='tight');plt.close(fig)
    pred=pd.read_parquet(OUT/'engineering_predictions.parquet');events=pd.read_csv(OUT/'tables/annotated_events.csv')
    event=events[events.run=='S01R01'].iloc[0];start=event.onset-8;stop=event.offset+8
    from replay_plot import plot_comparison,comparison_thresholds
    fig=plot_comparison(pred[pred.condition=='original'],events,'S01R01',start,stop,
        comparison_thresholds('S01'),'First annotated S01R01 event · two frozen operating points',time_origin=event.onset)
    fig.savefig(dest/'frozen_replay.png',dpi=190,bbox_inches='tight');plt.close(fig)
    features=pd.read_csv(OUT/'tables/feature_approach_summary.csv')
    time=features[features.model=='LDA-time'].iloc[0];spectral=features[features.model=='LDA-frequency'].iloc[0]
    slides=[
    dict(title='Freezing of gait in Parkinson’s disease',tag='Wearable accelerometer detection | Research question',image=OUT/'figures/project_pipeline.png',seconds=35,
        points=['Detect ongoing freezing in an unseen participant with Parkinson’s disease.',
                'Measure missed episodes, cue burden, latency and availability together.'],
        notes='Introduce the intended user: a person with Parkinson’s disease who experiences freezing of gait. Our system replays wearable accelerometer data, recognizes a state and triggers simulated assistance. The engineering question is not just whether a classifier is accurate, but whether its output can drive a useful cue controller. We measure recognition, nuisance cues, delay and unavailable time. Explain at the start that this is a retrospective laboratory-data study; it does not measure whether auditory assistance improves walking.'),
    dict(title='Ten participants, 237 annotated episodes',tag='Data and scope',image=OUT/'figures/participant_composition.png',seconds=55,
        points=['17 recordings; 3 triaxial sensors; 64 Hz; 297.1 annotated minutes.',
                'Eight participants froze. Repeated windows do not create new participants.'],
        notes='Describe ankle, thigh and trunk acceleration. Label zero means outside the experiment and is excluded; non-freezing includes standing, walking and turning. Two participants have no observed freezing and still contribute specificity and nuisance-cue measurements. Exposure and episode counts vary greatly across people. Stress that ten participants is a proof-of-concept limitation even though there are nearly two million samples. We report participant-level outcomes and keep every run from a participant together. Additional simulated conditions do not increase the sample size.'),
    dict(title='Quality checks precede signal filtering',tag='Processing',image=OUT/'figures/quality_control.png',seconds=60,
        points=['Reject all-zero sensor vectors and >8 g samples; split at every gap.',
                'Reset all state at gaps; streaming and future-invariance checks pass.'],
        notes='Show the abrupt large-value burst and the long sensor dropout. Filtering cannot reconstruct missing readings, and an impulse can contaminate later filtered samples. We therefore gate raw samples before filtering, never interpolate long gaps, and reset filter/controller state at each new valid segment. The eight-g rule is an analysis heuristic, not a verified hardware range; a sixteen-g sensitivity refit is supplied. One second of settling and a full trailing window are required after every reset. All original freeze events remain in the evaluation denominator so unavailability is not rewarded.'),
    dict(title='Classifier discrimination across thresholds',tag='ROC-AUC and decoder comparison',image=OUT/'figures/classifier_roc.png',seconds=70,
        points=['Primary combined-feature ROC-AUC: LDA 0.901; LR 0.897. Eight eligible held-out participants.',
                'LDA uses covariance shrinkage; LR uses L2 regularization and class weights.'],
        notes='ROC-AUC measures ranking across thresholds; balanced accuracy evaluates a selected threshold. Curves average participants equally; the AUCs are computed on continuous held-out scores and then averaged. S04 and S10 have no freezes, so their AUC and freezing sensitivity are undefined; they remain in specificity and false-cue outcomes. Explain the original primary comparison: combined features, four-second windows and all three sensors. LDA uses covariance shrinkage and LR uses L2 regularization with balanced class weights. They are compact linear decoders; the comparisons do not establish a clear winner. Average precision and F1 are in the report, because ROC-AUC alone does not characterize precision under class imbalance. Cue burden and missed events remain separate system outcomes.'),
    dict(title='Hold out the participant during all tuning',tag='Validation',image=dest/'validation_design.png',seconds=75,
        points=['Outer test: one participant. Inner tuning: grouped folds on the other nine.',
                'Scaling, shrinkage, threshold and cue policy never use outer-test labels.'],
        notes='Walk through the pictured S01 example. All S01 runs are held out. On the other nine participants, each inner split fits the scaler/model on its training people and predicts the validation people. Those inner predictions choose settings. The final fold model is refitted on all nine training participants and applied to S01 once. Repeat for all ten outer participants. This prevents overlapping windows from the same person entering both sides of a split. Bootstrap intervals resample people, condition on these fitted folds, and do not capture all training uncertainty. The architecture itself was chosen after earlier exploratory results.'),
    dict(title='A decoder score becomes an assistance cue',tag='Actuator and feedback',image=dest/'frozen_replay.png',seconds=80,
        points=['Amber = annotated freezing; green circles = in-freeze cues; red crosses = false cues.',
                'The reference controller produces nuisance cues outside the short episode.'],
        notes='Explain probability/score, threshold, persistence and cooldown. The reference uses a threshold selected for inner balanced accuracy, two positive decisions and a two-second cooldown. The second panel shows a frozen cue-aware policy selected on the other nine participants. This first-event S01 example is fixed independently of model success; it is not a substitute for cohort results. Use the saved replay figure to explain the frozen systems, then show the sensor-outage results on the following slides. The notebook uses static figures without interactive controls.'),
    dict(title='Lower cue burden has a measurable cost',tag='Nested controller study',image=OUT/'figures/engineering_tradeoffs.png',seconds=70,
        points=[f'Macro false cues: {r.false_cues_per_available_minute:.2f} → {q.false_cues_per_available_minute:.2f}/available min ({reduction:.0%} lower).',
                f'Macro event sensitivity: {r.event_sensitivity:.1%} → {q.event_sensitivity:.1%}; conditional latency increases.'],
        notes='State the objective explicitly: maximize inner mean event sensitivity subject to an illustrative mean nuisance-cue budget of two per available minute. Threshold, persistence, cooldown and shrinkage are selected together using inner data only. The held-out result is a reduction in false-cue burden with lower event sensitivity and longer conditional latency. The duration plot exposes where the loss occurs, particularly short episodes. Explain that conditional latency excludes misses, so sensitivity must always accompany it. The target is an engineering illustration without clinical endorsement. Neither setting is universally better; a clinical operating point requires intended-user requirements.'),
    dict(title='Sensor faults can hide behind retained-window accuracy',tag='Frozen-system stress tests',image=OUT/'figures/sensor_stress.png',seconds=65,
        points=['30° coordinate rotation, +10% gain, and a defined 20% trunk outage.',
                f'Outage decision coverage: {q.pooled_decision_coverage:.1%} → {drop.pooled_decision_coverage:.1%}; all-event sensitivity falls.'],
        notes='The perturbations affect only outer-test raw inputs; trained models, scaling, thresholds and cue policies remain frozen. Quality gates and the signal pipeline are rerun, so dropout correctly creates unavailable time rather than fabricated measurements. Classification accuracy on retained windows can remain fairly stable while the system misses more original events. Our coverage and all-event sensitivity reveal that failure. The rotation mixes x/z and leaves the designated vertical y axis unchanged. Gravity aligned with y is unchanged, so arbitrary pitch/roll and changed gravity projection are not evaluated. Rotation is a coordinate transformation, not a physical displacement simulation; outage is not reattachment. Repeated remounting sessions and held-out-session testing remain future work. Fault schedules are defined stress tests, not estimates of real-world failure rates. These data remain the same ten laboratory participants.'),
    dict(title='How many accelerometers are needed?',tag='Sensor contribution and limits',image=OUT/'figures/sensor_subsets.png',seconds=55,
        points=['Three triaxial accelerometers: ankle, thigh and trunk; nine acceleration channels.',
                'Adding thigh raises observed AUC; trunk adds no clear gain. Redundancy is not established.'],
        notes='The nested four-second combined-feature comparison tests ankle alone, ankle plus thigh, and all three sensors. LDA macro ROC-AUC is 0.887, 0.902 and 0.901; LR is 0.887, 0.904 and 0.897. The ankle alone already discriminates, the thigh increases observed mean AUC, and the trunk provides no clear incremental improvement. These are exploratory comparisons with participant uncertainty, not proof of necessity or redundancy. We have not tested thigh alone, trunk alone or ankle plus trunk. All subsets use a common three-sensor quality mask, so removing a sensor here does not demonstrate improved availability. Evaluate all seven nonempty subsets with training-only subset selection and independent validation before committing to a minimal device. Host timing and storage do not establish wearable deployment performance.'),
    dict(title='What the project establishes—and what comes next',tag='Conclusions',image=OUT/'figures/project_pipeline.png',seconds=35,
        points=['Working causal pipeline, transparent validation, cue trade-offs and sensor-fault evidence.',
                'Next: independent participants, repeated sensor reattachment, user requirements and target hardware.'],
        notes='Close with the engineering evidence: complete sensor-to-feedback replay; separate feature and decoder comparisons; quality handling before filtering; nested, participant-separated model and controller selection; all-event, latency and availability scoring; and controlled sensor stresses. The project does not establish clinical benefit or broad generalization. Next steps are intended-user requirements, locking an operating point, independent daily-living validation, target-device benchmarks and prospective evaluation under appropriate approval. Point the audience to the executed notebook, full prediction/fold audit and reproducible package for details. Take questions about participant separation, latency conditioning, nuisance-cue budgets or missing-sensor handling.')]
    assert sum(s['seconds'] for s in slides)==600
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    pdf=canvas.Canvas(str(dest/'Project_Presentation.pdf'),pagesize=(960,540))
    pdf.setTitle('Wearable Accelerometer Detection of Freezing of Gait in Parkinson’s Disease')
    notes=['# Scientific presentation: speaker notes\n\nTen slides with a planned ten-minute speaking/demo budget. Rehearse and adjust to speaking rate. The deck contains scientific content, without grading or submission instructions.\n']
    def rgb(h):return RGBColor.from_string(h.lstrip('#'))
    def textbox(slide,x,y,w,h,text,size=18,bold=False,color=INK):
        shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        tf=shape.text_frame;tf.word_wrap=True
        for i,line in enumerate(text.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Aptos'
            p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color)
        return shape
    def fit_image(path,x,y,w,h,slide):
        with PILImage.open(path) as im:ratio=im.width/im.height
        dw=min(w,h*ratio);dh=dw/ratio
        slide.shapes.add_picture(str(path),Inches(x+(w-dw)/2),Inches(y+(h-dh)/2),width=Inches(dw),height=Inches(dh))
        px=x*72+(w*72-dw*72)/2;py=540-(y+h)*72+(h*72-dh*72)/2
        pdf.drawImage(ImageReader(str(path)),px,py,width=dw*72,height=dh*72,mask='auto')
    for i,s in enumerate(slides):
        slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=rgb('#ffffff')
        pdf.setFillColor(colors.white);pdf.rect(0,0,960,540,fill=1,stroke=0)
        textbox(slide,.5,.22,12.3,.65,s['title'],26,True,BLUE)
        textbox(slide,.52,.89,12,.3,s['tag'],12,False,'#617784')
        pdf.setFillColor(colors.HexColor(BLUE));pdf.setFont('Helvetica-Bold',25);pdf.drawString(38,493,s['title'])
        pdf.setFillColor(colors.HexColor('#617784'));pdf.setFont('Helvetica',12);pdf.drawString(38,461,s['tag'])
        fit_image(s['image'],.5,1.35,12.3,4.25,slide)
        for j,point in enumerate(s['points']):
            textbox(slide,.55,5.8+j*.48,12.1,.48,'• '+point,17)
            paragraph=Paragraph('• '+point,ParagraphStyle('slidepoint',fontName='Helvetica',fontSize=16,leading=19,textColor=colors.HexColor(INK)))
            _,height=paragraph.wrap(875,50);paragraph.drawOn(pdf,40,114-j*34-height)
        if i==0:
            team='Tyler Jung · Misk · Jeddy Xu · Xixa Leka · Jiya Naik'
            textbox(slide,.55,6.76,12,.25,team,10,False,'#617784')
            pdf.setFont('Helvetica',10);pdf.setFillColor(colors.HexColor('#617784'));pdf.drawString(40,37,team)
        footer=(f'Daphnet | Exploratory study, n=10 | {i+1}/10' if i<9 else
            'Bächlin et al., IEEE TITB (2010) | Dataset DOI 10.24432/C56K78 | AI-assisted code, figures and drafting | 10/10')
        textbox(slide,.55,7.1,12,.25,footer,9,False,'#617784')
        pdf.setFont('Helvetica',9);pdf.setFillColor(colors.HexColor('#617784'));pdf.drawString(40,20,footer)
        slide.notes_slide.notes_text_frame.text=s['notes']+'\n\nSources: Bächlin et al., IEEE TITB 2010; Daphnet DOI 10.24432/C56K78; local evaluated CSV/Parquet outputs. AI-assisted code and drafting.'
        notes.append(f"## {i+1}. {s['title']} ({s['seconds']} s)\n\n{s['notes']}\n")
        pdf.showPage()
    prs.save(dest/'Project_Presentation.pptx');pdf.save()
    notes.append('''## Questions to prepare for

- **Why only ten participants?** This public benchmark supports a proof of concept; windows do not replace participant diversity. Independent validation remains necessary.
- **Why nested participant separation?** It keeps identity and overlapping windows out of each held-out fold’s tuning.
- **What does the cue budget mean?** An illustrative inner mean constraint; it is neither clinically endorsed nor an individual-patient guarantee.
- **Did the system improve walking?** No treatment effect was measured; cues are simulated on unchanged recordings.
- **Why retain all events during outages?** Otherwise missing-sensor abstention could inflate apparent sensitivity.
- **Why is latency conditional?** Missed events have no detection time; report their frequency beside latency.
- **Do simulated faults establish real-world robustness?** They establish behavior under those defined transformations only.
- **What should be deployed?** Both settings remain research prototypes pending user-informed requirements and external/hardware validation.
- **Why retain 64 Hz when the inverse median timestamp interval gives 62.5 Hz?** Integer-millisecond quantization produces 15/16-ms intervals; whole-record timing agrees with 64 Hz within 0.625 ms. Resampling to the inverse median would introduce an error.

References: Bächlin et al. (2010), IEEE TITB 14(2):436–446; Daphnet dataset DOI 10.24432/C56K78. OpenAI Codex assisted code, figures and drafting.
''')
    (dest/'SPEAKER_NOTES.md').write_text('\n'.join(notes))
    assert len(PdfReader(dest/'Project_Presentation.pdf').pages)==10
    print('Created editable 10-slide deck, PDF and speaker notes.')
    return dest

if __name__=='__main__':make_presentation()
