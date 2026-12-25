# First run

Install with python -m pip install -e ".[test,chime]".
Run python -m pytest -q and pilotproxy --help.

Start with synthetic detector and estimator tests. Telescope archive access
requires its own credentials. Follow START_HERE.md for the fixed words, testing
and receiver configuration. The fixed words use the packaged RFIsher channel
table, whose power scale converts a shelf to the forecast's additive-power
units.
