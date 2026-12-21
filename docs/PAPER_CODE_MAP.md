# Core calculation

| Quantity | Implementation |
|---|---|
| Fixed-point projection and fine spectrum | cuda/pilotproxy_detector.cu; fxfft.py |
| Fine statistic `[n_peak, d_rho]` and Q16 keep test | fine_decision.py; cuda/pilotproxy_decision.h |
| Fixed word from the tolerance, the coupling and the detector geometry | fixed_word.py; channel_table.py |
| Coupling rule `f_c`, `f_n` from the phase test | fixed_word.py (`coupling_rule`, `steady_coupling`, `phase_call`) |
| Temporal factor, phase test, day blocks, `N_eff`, simulated quantile, redundant coupling `gamma_b` | coupling.py; tests/core/test_coupling.py |
| Receiver configuration and mask application | runtime_bundle.py; fixed_word_bundle.py; kotekan |

The response table comes from RFIsher's flat unit-additive-power model, schema
v3. Its power scale turns a shelf into covariance units, and the fixed word bounds the
mean and the mean square of the shelf over the kept frames at the tolerated shelves. The score itself is not a power estimate. Detector validation, power-estimator
validation, and runtime mask correctness remain distinct checks.
