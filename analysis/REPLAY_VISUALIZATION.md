# Reading the replay

The old blue line was a binary state, not a continuous measurement: a value of one meant the model kept predicting freezing. The vertical orange lines were repeated simulated cues, permitted after two positive decisions and the two-second cooldown; they were not additional annotated freezes.

The same fixed first-event example and held-out LR predictions are retained. The displayed interval contains **1 cue during annotated freezing and 8 false cues outside freezing**. This exposes model error rather than hiding it. A cue is classified by its timestamp in the original half-open event interval; repeated in-event cues do not count as additional detected episodes. These counts apply only to this view, not the whole recording or cohort.

The compact replacement uses three panels: sensor input, score/threshold, and aligned annotation/prediction/cue lanes. Summary cards report annotated/predicted freezing time and cue counts for the displayed interval. Green circles mark in-freeze cues; red crosses mark false cues. Hatching denotes unavailable decisions or annotations outside the experiment. State spans use saved decision coverage, including a value already available at the left edge, and do not bridge quality gaps. Static examples use time relative to the original onset. The shared notebook contains no interactive widgets.

The classifier, threshold-selection process, persistence, cooldown and benchmark predictions are unchanged. The reference and cue-aware comparison also separates scores from cue markers on dedicated axes. Cues are simulated timestamps and their marker height has no physical amplitude or duration meaning.
