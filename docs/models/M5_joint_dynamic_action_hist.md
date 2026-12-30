# M5_joint_dynamic_action_hist

An additive member of family M5 combining dynamic inference and action history.
Implementation: `src/m5_dynamic_action_history_v1/`. Existing models, runners,
registries and saved fits are unchanged.

## Scientific definition

The pre-choice prior is

\[
\rho_t=\lambda\rho_t^A+(1-\lambda)\rho_t^D,\qquad 0\leq\lambda\leq1.
\]

Action history resets to 0.5 each physical session and updates after prediction:

\[
\rho^A_{t+1}=\rho^A_t+\alpha_A(A_t-\rho^A_t).
\]

A valid recorded binary choice updates action history independently of duration
or feedback validity. Missing choices preserve the state. Dynamic inference is
the unchanged full-M5 static-prototype capped-tail HSMM, resetting to
`P(N,r=1)=1` each session, with

\[
\theta=(0.5,\sigma(-\delta_0),\sigma(\delta_0)),\quad
h_B(r)=\sigma(a_h+b_h(r-23)),\quad h_N(r)=h_B(r)/2.
\]

Feedback conditions the dynamic state after prediction. Elapsed-trial transition
occurs even without feedback, except after the final trial. The final run-length
bin represents R>=65 and retains survival mass. No true block identities or run
lengths enter prediction. There is no WSLS state, parameter, source fit, or weight.

The mixture enters the unchanged Bayesian sensory readout before inference,
followed by the same category-dependent lapse. The full quadratic decision
region, valid-choice mask and logarithm-only probability clamp follow full M5.

Ten independent fitted parameters, in scientific export order:

```
w, s0, ell_short, ell_long, kappa, action_logit, ah, delta0, bh, weight_action
```

The first nine use existing M0/M2 raw transforms. Action alpha is the sigmoid of
its logit. The tenth is a direct closed-interval weight;
`weight_dynamic=1-weight_action` is derived. There is no fitted sensory weight.

As in full M5, `sensory_only` is an explicit protected neutral-history fallback,
with prior exactly 0.5. It is separately labeled rather than represented as an
extra free mixture component. Selected sensory-only exports mark history
parameters and weights inactive; donor coordinates remain in provenance.

## Initialization and fitting

Each chronological 9-training / 3-validation / 1-test full-session window starts
independently from its three saved winners: M0 sensory, M1 action kernel and
M2 dynamic block length. Initialize from M0's five sensory values, M1's action
logit, M2's three dynamic coordinates, and lambda=0.5. The action and dynamic
protected references retain their own sensory vectors at lambda=1 and lambda=0;
the optional sensory fallback retains M0's sensory values.

All three donors must reproduce saved training probabilities and mean NLL within
1e-9, even when sensory fallback selection is disabled. Missing or inconsistent
sources are errors. Finite completed unconverged sources are flagged and used by
default; recorded optimization exceptions are rejected. Source models are never
automatically refitted. Validation/test data cannot enter the fitting entry point.

1. Search the deterministic interval grid 0, 0.1, ..., 1, then refine the weight
   with bounded SLSQP. Explicitly check both endpoints on every weight visit.
2. Repeat sensory five -> action logit -> dynamic three -> closing weight update.
   The closing weight update also starts the next cycle.
3. Retain the best complete evaluated checkpoint on the working path. Select
   the final lowest training-NLL checkpoint across that path and protected
   references, keeping reference and working-path status separate.

Defaults match full M5 for the retained blocks: 100 maximum cycles, 20 weight
iterations, 40 sensory iterations, 15 action iterations and 40 dynamic iterations
per visit. Block patience is five, cycle patience three, cumulative improvement
tolerance 1e-7 mean NLL per valid trial, stationarity tolerance 1e-5. Weight
stationarity uses `lambda-clip(lambda-dNLL/dlambda,0,1)`. A plateau without
stationarity and reaching the cycle cap are not convergence.

Fixed histories are detached and cached only within each block visit. Active
action/dynamic updates replay from session start with their complete gradient
graphs. Zero-weight blocks are skipped; later weight visits can reactivate them.
Failures retain the best valid complete checkpoint and are explicitly reported.
Default tail policy is `report`, with source threshold 0.01 as diagnostic context;
finite normalized dynamic states remain required. No random starts, cross-window
carryover, automatic budget escalation, penalties or final joint optimization
are introduced. Exact ties retain the first candidate (protected-reference order:
action, dynamic, sensory). Stationarity does not imply global optimality or
identification, particularly when histories overlap or a component is inactive.

## Runner and outputs

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_m5_joint_dynamic_action_hist_sliding_window.py \
  --raw-data-root /path/to/SCHR_MC08 \
  --registry config/m5_joint_dynamic_action_hist_v1.json \
  --source-results-dir results_sliding_window \
  --threads 1
```

Matching configurations are provided for MC06, MC07 and YH24LG with `_mc06`,
`_mc07`, `_yh24lg` suffixes. Default output namespace:
`results_sliding_window/M5_joint_dynamic_action_hist/<mouse>/full_session_matched_v1/`.

Outputs follow the existing M5 layout: full fit/visit history, source provenance,
reference equivalence, all ten parameter displacements, trial predictions,
split/session NLL metrics, dynamic tail diagnostics and fixed-parameter
action/dynamic allocation diagnostics (not profile likelihoods).
Validation/test prediction occurs only after training selection; every session
resets independently. No separate session-prefix fine-tuning is performed.

`--window-id`, `--window-limit` and explicit iteration overrides are recorded.
`--resume` verifies completed artifacts and the full expected visit inventory;
it does not continue interrupted optimizer visits. Stale/incomplete results
require inspection and explicit `--overwrite`, limited to the selected new-model
window. The runner hashes its dependency packages, including M2.

Compatibility: the unchanged original full-M5 runner hashes all Python files
under `src`; adding a package can make its old resume fingerprints stale. Saved
fits are untouched and no old-runner validation is bypassed.

## Tests

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
python -m pytest -q tests/test_m5_dynamic_action_history.py \
  tests/test_m5_dynamic_action_sources_and_runner.py
```

Checks cover all ten finite-difference gradients, cached active-block gradients,
standalone boundaries beyond the tail cap, full-M5 zero-WSLS equivalence, causal
updates, session resets, training-only fitting, endpoint stationarity, tail
reporting, failure/checkpoint retention, iteration policy, independent source
predictions with distinct sensory vectors, and synthetic rolling outputs,
checksums, complete-journal resume and source integrity.
