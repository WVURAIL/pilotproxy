# Core calculation

| Quantity | Implementation |
|---|---|
| Fixed-point projection and fine spectrum | cuda/pilotproxy_detector.cu; fxfft.py |
| Frame powers | fine_reduction.py |
| Exact rank score and Q16 keep boundary | fine_decision.py; detectors/narrowband_marker/scores.py |
| Fixed word from the tolerance, the coupling and the detector geometry | fixed_word.py; channel_table.py |
| Receiver configuration and mask application | runtime_bundle.py; fixed_word_bundle.py; kotekan |

The response table comes from RFIsher's flat unit-additive-power model, schema
v3. Its power scale turns a shelf into covariance units, and the fixed word bounds the
pilot of each kept frame at the tolerated shelf. The score itself is not a power estimate. Detector validation, power-estimator
validation, and runtime mask correctness remain distinct checks.
