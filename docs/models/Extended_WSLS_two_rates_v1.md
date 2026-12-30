# Extended WSLS with separate win and loss learning rates

`Extended_WSLS_two_rates_v1` is a separate sensory-free model. Existing model
code, configurations, launchers and results are unchanged. Its Python packages
live under `model_extensions/` because legacy resume fingerprints hash every
Python file beneath `src/`; adding a package there would invalidate old fits.

## Model and fitting

The four fitted coordinates are `ell_short`, `ell_long`, `a_win`, `a_loss`.
The lapse rates retain the original sigmoid transform and category-dependent
lapse mixture. `alpha_win = sigmoid(a_win)` and `alpha_loss = sigmoid(a_loss)`.
Each physical session starts with belief `pi = 0.5`.

The current choice is predicted from the pre-update belief. After valid
feedback, `pi_next = pi + alpha_outcome * (category_long - pi)`. A correct
reconstructed choice uses `alpha_win`; an incorrect choice uses `alpha_loss`.
"Loss/switch" refers to learning after an incorrect choice, not a block switch
or the mere observation of a changed choice. Trials without valid feedback
carry the belief forward. Feedback-valid trials with an undefined outcome
raise an error. The existing data preparation marks feedback valid only when
it reconstructs a binary choice from reward/punishment and a binary category.
Duration is never used in the prediction or update. The original
category-dependent lapse convention is retained.

Fitting uses full-batch pooled-trial choice NLL and the original L-BFGS setup:
250 maximum outer steps, learning rate 1, history size 10, 20 maximum closure
evaluations per step, strong-Wolfe search, gradient tolerance 1e-9 and change
tolerance 1e-12. The original scientific convergence gates also apply. A
window with no converged start fails rather than selecting an unconverged fit.
The converged start with the lowest recalculated training NLL wins; validation
is monitored and held-out test sessions never enter optimization or selection.
The numerical optimizer learning rate is distinct from the two fitted
behavioral learning rates.

Windows contain 9 chronological training sessions, 3 validation sessions and
1 following held-out test session, advancing by one session. The bash launcher
uses the same `full_session_matched` workflow as the supplied flat-pool example:
full sessions in the rolling stage, independent belief resets in every session.

## Eight fixed initializations

The old M0 lapse pair is retained exactly by start ID. Both learning-rate
marginals use the original eight alpha values; the loss ordering supplies
asymmetric starts without increasing the number of fits. These are joint
starts, not a Cartesian grid, and every start is independent.

| Start | alpha_win | alpha_loss |
|---|---:|---:|
| 1 | 0.02 | 0.02 |
| 2 | 0.05 | 0.70 |
| 3 | 0.10 | 0.50 |
| 4 | 0.20 | 0.35 |
| 5 | 0.35 | 0.20 |
| 6 | 0.50 | 0.10 |
| 7 | 0.70 | 0.05 |
| 8 | 0.90 | 0.90 |

The table is checksummed and frozen in
`config/initializations/extended_wsls_two_rates_v1_starts.json`.

## Run

From the repository root:

```bash
mkdir -p logs/flat_start_pool_two_rate_wsls
nohup bash scripts/run_extended_wsls_two_rates_flat_pool.sh MC16 \
  > logs/flat_start_pool_two_rate_wsls/MC16.out 2>&1 &
tail -f logs/flat_start_pool_two_rate_wsls/MC16.out
```

The default is `WORKERS=36`. Each worker fits one initialization of one window
using one CPU thread. As soon as a worker finishes, it takes the next queued
start from the same or another window. A window's finalization is queued when
all eight starts finish. There are no fixed four-window batches or barriers.
Finalization writes the winner, predictions, metrics and figures using the
same functions as the ordinary new-model runner. The final global figure pass
reuses completed fits. Adjust resource usage with `WORKERS=8`, for example.

For all six subjects, using the same pool size within each subject and running
subjects in sequence:

```bash
nohup bash scripts/run_extended_wsls_two_rates_all_subjects.sh \
  > logs/flat_start_pool_two_rate_wsls/all_subjects.out 2>&1 &
```

The batch launcher also accepts a subject subset, e.g. `MC16 MC17`.
It supports MC06, MC07, MC08, MC16, MC17 and YH24LG, retaining each subject's
existing data adapter and frozen session split. With the current splits these
have 32, 30, 30, 66, 10 and 36 windows respectively: 204 windows / 1,632 starts.
The launcher does not stop or modify other running jobs.

Read-only data audit: `bash scripts/run_extended_wsls_two_rates_flat_pool.sh MC16 --check-only`.
Task planning without fitting: append `--plan-only` (creates only the new
model's preparation/cache files).

## Outputs and resume

The existing Extended WSLS folder layout and figure families are retained
under the new model ID:

`results_sliding_window/Extended_WSLS_two_rates_v1/<SUBJECT>/full_session_matched_v1/`

Each window includes the eight start results, winner summary, per-trial
predictions, split/session metrics, block audit, psychometrics, rare-trial and
block-transition panels, optimization histories, best-parameter comparisons,
and parameter trajectories. Diagnostics include both learning rates and use
readable win/loss labels. Global pooled panels use the original pooling engine.
Figures are written in the same PNG/PDF formats as the original model.

Rerunning the same command resumes. Completed windows are skipped only when
code, configurations, data, window membership and optimizer context match.
Finished starts are reused only from matching metadata caches; bare start JSON
files without provenance are not trusted. Missing figure or prediction files
are regenerated from the saved fit. Code/configuration changes during a live
fit cause a provenance error rather than stamping the old computation with a
new fingerprint. Logs/cache use `logs/flat_start_pool_two_rate_wsls/`.

## Verification

`tests/test_extended_wsls_two_rates.py` checks tied-rate nesting against the
original model (including gradients), outcome-specific updates, feedback and
test masks, session resets, duration independence, finite gradients, all three
optimizer modes, eight-start registry parity, direct/spawn equivalence,
training-only winner selection, two-window flat scheduling and finalization,
global/local figures, artifact repair, resume and saturated-logit averaging.
Production tolerances are not relaxed by these tests; their cheap integration
fixtures use a separately replaced in-memory registry.
