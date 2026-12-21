# Detector-to-threshold workflow

Each channel's word is fixed. It is set from the residual power the BAO forecast tolerates, the coupling
rule of the DTV and the detector geometry, and it is never calibrated on captures or on a run.
[FIXED_WORD.md](FIXED_WORD.md) gives the formula, the inputs and the commands, and
[RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md) the steps on a telescope.

1. Write the inputs with `tools/build_fixed_word_inputs.py`: the coupling rule (`f_c` from the phase call and
   `N`), the second test, the checked power limits, the pilot passband factor as the detector reads the pilot, and
   the null level of the channelizer model and the deployed weights.
2. Write the word table with `pilotproxy fixed-words`.
3. Export a bundle of the channels to mask and the channel-37 control with `export-runtime-weight-bundle`, and
   bind the words with `bind-fixed-words`, detect-only. List the other DTV channels as permanently masked.
4. Run detect-only to check the detector on the telescope, bind again with `--qualify` and the run's report,
   then run masked.

The channel table supplies `power_scale`. The simple model assigns temperature Tsys*x and spreads its
squared amplitude uniformly over the supported forecast modes, so a = power_scale * x^2 in mK^2. This
normalization is a model convention, not an empirical sky calibration. Calibrating words on data, and a
guard against a rising faint DTV level, are future work.
