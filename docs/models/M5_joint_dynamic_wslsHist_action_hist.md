# M5_joint_dynamic_wslsHist_action_hist

This is the first member of the new M5 family. Its package, registry files,
runner, tests, and output namespace are new. Existing models and their saved
fits are read-only sources. The other three proposed family members are
deferred.

## Scientific definition

For each physical session independently, action and WSLS history reset to
0.5. The action history updates after prediction from a valid recorded choice,
independently of duration and feedback validity:

\[
\rho^A_{t+1}=\rho^A_t+\alpha_A(A_t-\rho^A_t).
\]

The WSLS history updates after prediction from a feedback-valid true category:

\[
\rho^W_{t+1}=\rho^W_t+\alpha_W(C_t-\rho^W_t).
\]

Missing updates preserve each state exactly. A feedback-valid omission can
update WSLS/dynamic inference without updating action history. A recorded
action on an invalid-duration trial still updates action history.

Dynamic inference uses the existing static-prototype, capped-tail HSMM:

\[
\theta=(0.5,\sigma(-\delta_0),\sigma(\delta_0)),\qquad
h_B(r)=\sigma(a_h+b_h(r-23)),\quad h_N(r)=h_B(r)/2.
\]

Its session reset is P(N,r=1)=1. The r=65 bin represents R>=65 and retains
survival mass. Feedback conditioning occurs after prediction, followed by
elapsed-trial transition even when feedback is missing. There is no transition
after the final trial. True block identities and true run lengths never enter
prediction. The shared existing HSMM primitives are imported unchanged.

The three pre-choice priors combine before the Bayesian sensory calculation:

\[
\rho_t=a\rho^A_t+b\rho^W_t+(1-a-b)\rho^D_t,
\quad a\ge0,\ b\ge0,\ a+b\le1,
\]
\[
p_t=(1-\epsilon_t)B(s_t,\rho_t;\theta_S)+\epsilon_t/2.
\]

The five sensory/lapse parameters, category-dependent lapse, and full quadratic
Gaussian decision-region solver are exactly those of the existing models.
Only the probability passed to likelihood logarithms is clamped. There is
no output-probability mixing and no additional fitted sensory weight.

## Parameters and coordinates

The 12-coordinate scientific export order is

```
w, s0, ell_short, ell_long, kappa,
action_logit, wsls_logit, ah, delta0, bh,
weight_action, weight_wsls
```

The first ten coordinates have an independent raw optimizer representation.
M0/M2 encoders and decoders supply the unchanged sensory, prototype-contrast,
and hazard-slope transforms. Learning rates are sigmoid(action_logit) and
sigmoid(wsls_logit). Their logits are not mixture weights. Direct simplex
weights permit exact corners and edges; weight_dynamic=1-a-b.

An explicit `sensory_only` checkpoint represents the exact neutral-history
boundary with rho=0.5. It is a protected reference, not an extra parameter or
weight in the free model. Its stored inactive history coordinates remain
available for provenance; they do not influence its predictions.

## Independent rolling windows and source validation

The runner uses the existing `full_session_matched` chronological 9-training /
3-validation / 1-test windows with step size one. Every window initializes
independently from its own four fitted source winners:

| Block | Source |
|---|---|
| Sensory/lapse five | M0_sensory_v1 |
| Action learning logit | M1_action_kernel_v1 |
| WSLS learning logit | M1_stimulus_kernel_v1 |
| ah, delta0, bh | M2_dynamic_block_length_v1 |

No M5 winner carries into another window. This runner does not perform the
separate session-prefix fine-tuning stage. All rolling roles use full sessions.

The loader requires a completed source manifest, a unique saved winner, finite
raw parameters/NLL, and its saved trial predictions. It checks model/mouse,
window/session roles and ranks, source-registry checksums, raw/scientific
parameter agreement, training-row identities, durations, choices, categories,
feedback masks, and raw-data checksums. A recorded optimization exception is
rejected. A finite completed winner marked unconverged is used and explicitly
flagged, according to the user's selected policy. Missing winners or outputs
are reported; standalone models are never automatically refitted.

The source registries must agree on numerical moments, support, counts,
assignment checksum, precision, objective, and sensory numerical policy.
Historical free-text descriptions of the same task moments may differ.

Before optimization, M5 must reproduce saved training probabilities and NLL
for all four references within 1e-9 absolute tolerance. Different historical
solver versions or stale results therefore produce a visible error, rather
than silently supplying an incompatible initialization.

## Protected references

The complete source-model vector is retained for each reference, including
that model's own sensory parameters. Action, WSLS and dynamic embed at
(a,b,c)=(1,0,0),(0,1,0),(0,0,1), respectively. Sensory-only embeds through the
explicit neutral-history checkpoint.

The best returned complete vector is selected by freshly recalculated training
mean NLL across the assembled M5 run and all four references:

\[
J_{returned}\le\min(J_{sensory},J_A,J_W,J_D).
\]

This is a numerical training-objective guarantee against those saved fits,
not a guarantee of held-out improvement or a global optimum. Protected
reference eligibility and working-run convergence are recorded separately.
Returning a reference is explicitly identified as `reference:<name>`.
The working run's convergence and the selected checkpoint's stationarity are
separate fields. Top-level convergence requires both; an assembled run that
converges does not automatically certify a different returned reference.

## Conditional optimization

1. Hold the assembled parameters fixed. Evaluate a deterministic 0.1-spaced
   simplex grid (66 points), then refine weights with SLSQP. Check exact
   corners and optimize over the closed triangle, including its edges. This is one initialized
   fitting run, not 66 full fits.
2. Repeat weights -> sensory five -> action alpha -> WSLS alpha -> dynamic
   three. Every update minimizes the complete pooled M5 training mean NLL.
3. Close each cycle with a weight update before assessing improvement or
   stationarity. That update also begins the next cycle, avoiding duplicate
   solves. There is no final joint optimization.

Initialization occurs once per window. After each closing weight update, the
next cycle continues from the best complete checkpoint reached by the
conditional run. Up to 100 cycles are allowed by default, with early stopping;
100 is a cap rather than a required number. The four complete standalone
references remain protected for final training-NLL selection. Each saved
fit result records this agreement in `optimization_policy`.

Initial maximum iterations per visit are 20 for weights, 40 sensory, 15
action, 15 WSLS, and 40 dynamic. The main constrained weight solve receives the full weight budget; there
are no separate edge solves. Each L-BFGS API step uses max_iter=1 with a strong-Wolfe line
search, so an iteration is distinct from its objective evaluations. Maximum
line-search evaluations per step are configured as 20 using the existing
Torch convention. Every objective evaluation is counted separately.

Block early stopping uses five iterations without a cumulative improvement
of at least 1e-7 mean NLL per valid trial. Cycle stopping uses three cycles
without that cumulative improvement. The default maximum is 100 cycles.
Small raw-coordinate gradients and a direct-weight projected-gradient mapping
support the convergence check at tolerance 1e-5. A flat NLL with a large
gradient is labeled `nll_plateau_without_stationarity`; reaching the cycle
cap is `maximum_cycles`, not convergence. Alpha saturation is recorded.

Every scientific candidate is a complete ten-raw-coordinate/two-weight
checkpoint. Best feasible evaluated line-search candidates are retained,
fresh post-step objectives are checked, and the next stage starts from the
best complete working vector. If a rollback changes the active L-BFGS
coordinates, its curvature history is cleared. A failed block evaluation
restores the last good vector and is recorded as an optimization failure.

The assembled working path is kept separate from the best reference. It may
start worse and improve without being repeatedly erased by a reference
rollback. References protect final selection throughout.

Fixed history trajectories are detached and cached only for the current
block visit. Changing an alpha or dynamic parameter replays that history
from session start with its full gradient graph. Zero-weight history blocks
are skipped, while later weight visits can reactivate them. No random starts,
automatic budget escalation, or proximity penalties are introduced.

## Tail occupancy and overlapping histories

Per the user's selected policy, tail occupancy is reported and does not reject
a fit. State finiteness, nonnegativity and normalization still are checked,
including before transition renormalization. The source model's 0.01 tail
threshold remains available as diagnostic context, not a rejection rule.

Action, WSLS and dynamic histories may overlap and diverge during the task.
M5 does not penalize correlation, force separation, or favor action by default.
After selecting the training winner, it exports pairwise trajectory
correlations/differences and NLL under fixed-parameter pairwise weight
transfers. These are lightweight diagnostics, explicitly **not** profile
likelihoods or confidence intervals. No allocation diagnostic chooses the
fitted result or changes parameters. Expensive profile analysis and additional
full starts are deferred unless requested after inspecting actual fits.

## Runner and outputs

Example for MC08, after reviewing the new code:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_m5_joint_dynamic_wslsHist_action_hist_sliding_window.py \
  --raw-data-root /home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior/SCHR_MC08 \
  --registry config/m5_joint_dynamic_wslsHist_action_hist_v1.json \
  --threads 1
```

Subject-specific configurations also exist for MC06, MC07 and YH24LG.
Source fits default to `results_sliding_window`; `--source-results-dir` selects
another base without altering it. Outputs default to
`results_sliding_window/M5_joint_dynamic_wslsHist_action_hist/<mouse>/full_session_matched_v1/`.
Only M5 output paths are written.

`--window-id` selects explicit windows; `--window-limit` and iteration-budget
flags are explicit development overrides recorded in provenance. Execution
is sequential across windows, with one Torch thread by default and at most
32 configurable threads. There is no eight-start process pool.

Each window saves the full fit history, atomic per-visit journals, source
provenance and warnings, reference equivalence audit, initial/final parameter
displacements, full trial predictions, split/session metrics, block audit,
parameter history CSV, and fixed-parameter allocation diagnostics. Validation
and test predictions occur only after training selection. Source status and
working convergence remain visible even when a reference is returned.

`--resume` reuses a completed window only when source fits, registries,
model/fitting settings, raw-data hashes, source code and output artifact
checksums agree. An incomplete or stale result is not silently overwritten.
`--overwrite` explicitly replaces selected M5 window artifacts only. It never
touches source fits. Partial journals are for inspection; this version does
not resume midway through an optimizer visit. Old visit journals can remain
after an explicit overwrite; the fit result identifies the executed visits.

## Validation

Run the new scientific and integration tests:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
python -m pytest -q tests/test_m5_joint_history.py tests/test_m5_sources_and_runner.py
```

Tests cover all four exact boundaries beyond the run-length cap, independent
delta-rule references and causal masks, all twelve finite-difference gradients,
cached/full replay agreement, session resets, fitting-role guards, reference
fallback, monotone accepted visits, zero-weight re-entry, iteration budgets,
tail reporting, source mismatch rejection, finite-unconverged sources, complete
synthetic rolling exports, unchanged source files, and stale-resume rejection.

Weight-solver and stationarity failures retain the best valid complete
checkpoint and return an explicit failure record with convergence false.
Sensory-only fallback exports mark history parameters/weights inactive (NaN
in CSV), and allocation diagnostics are marked not applicable. Stored donor
coordinates remain available in checkpoint provenance only.

Finite, eligible complete candidates are recorded before differentiation. A
gradient failure therefore retains any likelihood improvement already evaluated.
Grid and corner evaluation failures preserve the best earlier weight candidate
and its audit events. Block setup failures (including cache/optimizer creation)
return the incoming valid checkpoint with an explicit failure status.

Overwrite clears the selected M5 window's previous visit journal after source
validation. Completed manifests hash every visit and the optimization checkpoint;
resume rejects missing, modified, or extra visit files. Older manifests without
journal hashes require an explicit rerun. Parameter-history CSV exports retain
column headers even when a failure occurs before any candidate is recorded.

## Optional neutral-kappa specification

The existing free-kappa configuration remains the default. The same implementation
also supports `kappa_mode: fixed_one` with a separate model ID and output namespace.
Kappa is then exactly 1 and absent from the free optimizer coordinates, while all
remaining parameters are refitted under the original optimization policy. See
[M5 with kappa fixed to 1](M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1.md)
for configurations, projected-reference checks and compatibility details.
