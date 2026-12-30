# M5_joint_wslsHist_action_hist

An additive member of family M5 with joint WSLS and action histories and no
dynamic inference. The full M5 implementation, previous registries/runners,
and saved fits are not modified. This implementation is in
`src/m5_wsls_action_history_v1/`.

## Scientific definition

For each physical session, both histories reset to 0.5. Before trial t:

\[
\rho_t=\lambda\rho_t^A+(1-\lambda)\rho_t^W,\qquad 0\leq\lambda\leq1.
\]

After prediction, the two states update independently:

\[
\rho_{t+1}^A=\rho_t^A+\alpha_A(A_t-\rho_t^A),\qquad
\rho_{t+1}^W=\rho_t^W+\alpha_W(C_t-\rho_t^W).
\]

Action updates require a recorded binary choice, independently of duration and
feedback validity. WSLS updates require valid category feedback. Missing updates
preserve the corresponding state. An omission can update WSLS without updating
action; an action on an invalid-duration row can update action history.
Only past trials affect the current prior. There are no block labels, hazards,
prototypes, run-length states, or dynamic donor fits in this model.

The shared full quadratic Bayesian sensory readout, category-dependent lapse,
likelihood mask, and probability-logarithm clamp follow existing M5 unchanged.
The mixture is applied to the prior before sensory inference.

Scientific export order (eight independent parameters):

```
w, s0, ell_short, ell_long, kappa, action_logit, wsls_logit, weight_action
```

The first seven have raw optimizer coordinates; the learning rates are sigmoids
of their logits. The eighth is a direct closed-interval weight. Exported
`weight_wsls = 1 - weight_action` is derived, not an additional parameter.
At either endpoint the unused learning rate is inactive. Identical histories
make the weight unidentifiable; no decorrelation penalty is imposed.

As in full M5, `sensory_only` is an explicit protected neutral-history fallback
with prior exactly 0.5. It represents the zero-learning-rate limit separately
from finite sigmoid logits; it is not an additional fitted mixture component.
If selected, exports label this mode, mark history parameters/weights inactive,
and omit allocation diagnostics. Stored donor values remain in provenance.

## Initialization and conditional fitting

Every chronological 9-training / 3-validation / 1-test full-session window
initializes independently from its own saved M0 sensory, M1 action-kernel, and
M1 stimulus-kernel winners. No carryover between windows, source refitting,
or separate session-prefix fine-tuning is performed.

The initial vector combines M0 sensory/lapse parameters with each M1 learning
logit and lambda=0.5. Protected action and WSLS references retain their own
complete sensory vectors at lambda=1 and lambda=0. The optional sensory
reference retains M0's own sensory parameters. All three donors must reproduce
saved training probabilities and mean NLL within 1e-9 before fitting, including
M0 when its fallback is disabled for final selection.
The source loader retains the full M5 checks of row identities, masks, raw-data
hashes, source registries, completed manifests, and unique finite winners.
Finite unconverged sources are flagged and used under the default policy;
recorded optimization exceptions are rejected. No dynamic source is loaded.

1. Evaluate the deterministic interval grid 0, 0.1, ..., 1, then refine lambda
   with bounded SLSQP. Explicitly check both endpoints on every weight visit.
2. Alternate sensory five -> action learning logit -> WSLS learning logit ->
   closing weight update. The closing weight update starts the next cycle.
3. Keep the best complete evaluated checkpoint in the working path, while
   protecting standalone references separately for final training-NLL selection.

Default budgets and tolerances match full M5 for all retained blocks: at most
100 cycles, 20 weight iterations, 40 sensory iterations, and 15 iterations for
each learning logit per visit. Block patience is five; cycle patience is three;
cumulative improvement tolerance is 1e-7 mean NLL per valid trial. Stationarity
uses raw gradients and the interval mapping
`lambda - clip(lambda - dNLL/dlambda, 0, 1)` with tolerance 1e-5.
A plateau without stationarity and a cycle cap are not convergence.

Inactive history blocks are skipped but later weight visits can reactivate
them. Fixed histories are detached and cached only per block visit. Active
learning-logit updates replay the complete history with autograd. Failed visits
retain the best valid complete checkpoint and report failure. Working-run
convergence and returned-checkpoint stationarity are recorded separately.
No random starts, budget escalation, proximity penalties, or final joint
optimization are introduced. Exact ties retain the first encountered candidate
(action, then WSLS, then sensory for protected-reference selection).
These checks certify local stationarity, not identification or a global optimum.

## Running and outputs

For MC08, using the same source-results base as the existing standalone fits:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_m5_joint_wslsHist_action_hist_sliding_window.py \
  --raw-data-root /path/to/SCHR_MC08 \
  --registry config/m5_joint_wslsHist_action_hist_v1.json \
  --source-results-dir results_sliding_window \
  --threads 1
```

Matching configurations also exist with `_mc06`, `_mc07`, and `_yh24lg`
suffixes. Outputs default to
`results_sliding_window/M5_joint_wslsHist_action_hist/<mouse>/full_session_matched_v1/`.
They include per-trial predictions, split/session NLL metrics, full fit history,
per-visit journals, source/equivalence provenance, parameter displacements,
and fixed-parameter action/WSLS weight-transfer diagnostics. Validation and test
predictions occur only after training selects the returned checkpoint.

`--window-id`, `--window-limit`, and explicit fitting-budget overrides follow
the full M5 runner. `--resume` skips only completed windows whose inputs, code,
and all output checksums still match; it does not continue interrupted visits.
Incomplete/stale windows require inspection and explicit `--overwrite`, which
replaces only the selected new-model window. No source files are written.
The new runner fingerprints its dependency packages rather than unrelated models.

Compatibility note: the unchanged **old full-M5 runner** fingerprints every
Python file under `src`. Adding any new package there can therefore make its
old `--resume` fingerprints stale. Existing full-M5 saved artifacts are untouched;
this addition does not change or bypass that runner's validation policy.

## Validation

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
python -m pytest -q tests/test_m5_wsls_action_history.py \
  tests/test_m5_wsls_action_sources_and_runner.py
```

Tests include standalone boundaries, full-M5 zero-dynamic equivalence, all eight
finite-difference gradients, causal masks/resets, cached replay, endpoint KKT
signs, identical/saturated histories, protected references with independent
standalone predictions and distinct donor sensory vectors, failures and budgets,
and a complete synthetic rolling window with output/resume/source integrity.
