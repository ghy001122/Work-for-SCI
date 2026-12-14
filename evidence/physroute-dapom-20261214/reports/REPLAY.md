# One-command CPU replay

From the evidence directory, use Python 3.10+ with NumPy and pandas:

~~~text
python -B src/replay.py
~~~

Keep assertions enabled. The default invocation prints a JSON record and
does not alter the input evidence. The optional `--save` additionally writes
`reports/CPU_REPLAY.json`. Paths resolve from the script, not the working
directory. No external project tree, AutoDL instance, new model fitting,
target archive, or web connection is required.

The starting point is **recorded counts and released spectra**, not an attempt
to repeat training or parse the raw RRUFF archives. The old analysis starts
from the original count tables in `tables/legacy/` (see
the original [replay guide](../../physroute-former-20261213/README.md)). The new analysis uses these records:

1. `inner_view.csv`, `inner_species.csv`, and `inner_peak_identity.csv`:
   check selected actions against the common R1-first group budgets,
   recompute each 22-species validation gate and compare with the menu lock.
   This checks decisions from the recorded constrained solutions, not a
   second sweep of the entire candidate library.
2. `configs/rule*.json`, `train_trials.csv`, fit logs and fold locks:
   recompute the guards, J and tie-breaking from the fixed training-side
   summaries. Verify the single trajectory, chosen checkpoint and fallbacks.
3. `configs/SEALS.json`, the eight `sealed/*.npz` shards and calibration
   records: verify the sealed digests, direction of transfer between the two
   11-species halves, spectrum and action keys, actual edit flags, expert-zero
   equality, and nearest scale projection on the complete output grid.
4. `official_peak_identity.csv`, `official_samples.csv`, and
   `fourstep_*.csv`: reconcile reference identities, TP/FP/FN, per-specimen
   scores, and the released arm of the independent replay. Recreate the
   ordered decomposition and relative-action evidence from the paired records.
5. Rebuild species-weighted means, four-condition differences, original
   stratified bootstrap draws and the tests for A, B and S; compare them to
   the archived tables and `configs/verdict.json`. Check the historical
   version of the two external cohorts separately.

The replay uses the original 0.10 detector's **saved** matches. It checks
their internal consistency but does not rerun peak detection from raw spectra,
nor certify statistical independence of repeatedly used development data.
External results remain retrospective. A mismatch should stop the command
with the relevant file, key or numerical discrepancy; no fallback or
automatic correction is performed by this command.
