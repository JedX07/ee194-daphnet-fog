# Signal verification and spectral sensitivity

## Sampling and causal timing checks

The inverse median interval is 62.5 Hz because integer-millisecond timestamps alternate between 15 and 16 ms. Whole-record elapsed-time estimates remain about 64 Hz, with maximum deviation from the nominal 64-Hz clock only **0.625 ms**. We therefore retain the documented 64-Hz sampling rate and do not resample these already uniform, quantized recordings to 62.5 Hz.

Stateful filtering in chunks of 1, 17, 64 or 127 samples exactly reproduces batch causal filtering in the tested sequence. A future perturbation that introduces invalid samples after sample 1200 leaves all verified pre-sample-1000 features unchanged, including a preceding quality gap. Results are in `signal_validation.json`; sample-clock and filter group-delay tables are supplied. Frequency-specific filter delay is not the entire detector latency. A 4-s model needs about **4.984 s** after a segment begins before its first decision; during steady operation, decisions update every 0.5 s.

## Exact spectral redundancy and exploratory ablations

For each axis, the implemented log freeze index equals log freeze power minus log locomotor power, with identical numerical floors. The 27 spectral features therefore have only 18 independent linear dimensions; the training-only diagnostic (S01 excluded) confirms rank **18**. Removing log freeze power leaves log locomotor power and log FI, from which the dropped feature can be reconstructed. No new predictive information is introduced. Changing coordinates can change regularization, so identical information does not guarantee identical learned scores.

A second sensitivity replaces the 4-s rectangular periodogram with Welch estimates: three overlapping 2-s periodic-Hann subsegments at 50% overlap inside each complete 4-s trailing window. The bands, sensor count, outer decision grid and decoders remain fixed. Bin spacing changes from 0.25 to 0.5 Hz; this is a comparison of estimator configurations, not an isolated proof that tapering alone caused any change. The historical published detector is untouched.

LDA macro balanced accuracy is **0.837** for the original rectangular features, **0.832** for the 18-feature representation and **0.829** for Welch. LR results, cue burden, paired conditional participant intervals and model sizes are also saved. There is no unambiguous overall gain, and the existing primary and cue-aware models are retained. These comparisons were added after the earlier results and are explicitly exploratory; selecting the highest outer score would require new validation.

## Diagnostic figures and limits

- `spectral_diagnostics`: PSD contrast and correlation use training participants only, excluding S01; PSD classes use the shared participants with pure windows in both classes. Shading describes across-participant variability.
- `causal_spectrograms`: a fixed S01 example illustrates 2-s versus 6-s trailing windows. Every spectrum is timestamped at its final available sample. Shared color limits are a visualization choice, not a trained normalization.
- `onset_aligned_features`: all 237 events are aligned for descriptive analysis, averaged within each of eight participants before averaging across people. Only available past decision values are carried up to the next update/segment boundary. Gaps remain unavailable. Positive offsets can occur after an event ends, and nearby freezes can contaminate a pre-onset baseline. This plot cannot establish prediction of future freezing and never supplies model inputs.
- `spectral_methods`: nested participant-separated comparisons and the fixed two-vote/two-second cue controller. All original events remain in scoring.

The clinical/dataset limitations are unchanged: ten laboratory participants, no independent external cohort or measured effect of cueing. The analyses evaluate the same current-state detection and simulated cueing system.

## References

Bächlin et al., IEEE TITB 14(2):436–446 (2010); Daphnet DOI 10.24432/C56K78. Implementation references: [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) and [causal SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html).
