# M5_pure_joint_dynamic_wslsHist_action_hist

Pure joint-prior member of M5. Combines action history, WSLS history, and
static-prototype dynamic block inference, then applies one shared pair of
category-dependent lapses. There is no sensory readout, sensory parameter,
current-duration dependence, or extra decision-temperature parameter.

Implementation: `src/m5_pure_joint_history_v1/`. Existing models, registries,
runners, and saved fits are read-only dependencies.

## Scientific definition

At each physical session start, action and WSLS histories reset to 0.5.
Prediction precedes updates:

\[
\rho^A_{t+1}=\rho^A_t+\alpha_A(A_t-\rho^A_t),\qquad
\rho^W_{t+1}=\rho^W_t+\alpha_W(C_t-\rho^W_t).
\]

Action updates require a finite binary recorded choice, independently of
category, duration, and feedback validity. WSLS updates require valid category
feedback. An unavailable update preserves that state exactly. A feedback-valid
omission can update WSLS and dynamic inference without updating action.

Dynamic inference reuses full M5's unchanged causal HSMM history function:

\[
\theta=(0.5,\sigma(-\delta_0),\sigma(\delta_0)),\quad
h_B(r)=\sigma(a_h+b_h(r-23)),\quad h_N(r)=h_B(r)/2,
\]
\[
\rho^D_t=\sum_{z,r}\xi_t(z,r)\theta_z.
\]

Each session starts with P(N,r=1)=1. The r=65 bin represents R>=65;
survival remains in that bin. Valid feedback conditions the current belief
after prediction. Elapsed-trial transition occurs between every pair of trials,
even without feedback, and never after the final trial. Neither true block
labels nor true run lengths enter inference.

Combine the pre-choice priors, with dynamic receiving the remaining weight:

\[
\rho_t=a\rho^A_t+b\rho^W_t+(1-a-b)\rho^D_t,
\qquad a\ge0,\ b\ge0,\ a+b\le1.
\]

Probability matching, followed by a single shared lapse:

\[
\epsilon_t=\ell_{short}\mathbf1(C_t=0)+\ell_{long}\mathbf1(C_t=1),
\qquad p_t=(1-\epsilon_t)\rho_t+\epsilon_t/2.
\]

The component histories contain no lapse adjustment. The category-dependent
lapse convention is inherited from the pure source models: current category
selects the lapse, but duration never affects choice probability.

Likelihood eligibility requires a finite binary choice AND a finite binary
category, independently of duration. Only the probability used inside likelihood
logarithms is clamped to [1e-12,1-1e-12]. Predictions are exported unclamped.

## Parameters

Nine independent scientific coordinates, in export order:

```
ell_short, ell_long, action_logit, wsls_logit, ah, delta0, bh,
weight_action, weight_wsls
```

Seven raw coordinates precede two direct closed-simplex weights. Learning rates
are sigmoid(action_logit) and sigmoid(wsls_logit). The lapse and dynamic
transforms are exactly those of Pure_dynamic_block_length_v1: lapses use
lapse_max*sigmoid(raw), ah is unconstrained, delta0 and bh use softplus(raw)
plus parameter_epsilon. weight_dynamic=1-a-b is derived, not a tenth parameter.
The exact source raw coordinates are copied, preserving saturated fitted rates.
There is no sensory-only fallback mode.

## Sources and shared-lapse initialization

Every chronological 9-training / 3-validation / 1-test full-session window
loads its own three saved winners:

| Component | Source | Coordinates copied |
|---|---|---|
| Action | Extended_action_v1 | fitted learning logit |
| WSLS | Extended_WSLS_v1 | fitted learning logit |
| Dynamic | Pure_dynamic_block_length_v1 | ah, delta0, bh |

All three sources also provide candidate lapse pairs. They are not averaged:

1. Assemble the shared history coordinates once from these three donors.
2. For each donor's complete lapse pair, initialize weights at (1/3,1/3),
   evaluate the 0.1-spaced simplex grid (66 points), then refine using SLSQP.
   Keep every history parameter and both lapses fixed during each search.
3. Select the complete candidate with the lowest freshly calculated joint
   training mean NLL. Exact ties retain action, then WSLS, then dynamic order.
4. Continue one conditional fitting path from that candidate. The shared lapse
   pair is now free to change; no source-specific lapse pairs remain active.

These are three initial weight searches, not three full fitting runs. All three
searches are journaled with their source names, input and selected checkpoints,
and scores. No parameters carry across windows. Sources are never refitted.

Before fitting or output mutation, require matching source manifests, a unique
finite winner, raw/scientific parameter agreement, matching registry hashes,
training trial identities, canonical values, raw-data checksums, and exact
source-corner predictions, masks, and NLL to 1e-9 tolerance. Completed finite
unconverged winners follow M5's explicit flag_and_use default; recorded source
optimization exceptions are rejected. Missing or incompatible sources fail
visibly without alternate inputs or automatic refits.

## Conditional fitting and selection

Every block minimizes the complete pooled training mean Bernoulli NLL:

\[
J=-\frac{1}{N_{valid}}\sum_{s\in train}\sum_{t\in V_s}
[A_{s,t}\log\tilde p_{s,t}+(1-A_{s,t})\log(1-\tilde p_{s,t})].
\]

After the three initial searches, repeat

```
shared lapses -> action learning logit -> WSLS learning logit
-> dynamic (ah, delta0, bh) -> closing weights
```

Weights are fixed through all four parameter visits. Each visit changes only
its own coordinates. The closing weight visit begins the next cycle. There is
no final joint optimization, random initialization, proximity penalty, source
refitting, or automatic budget escalation.

Defaults match full M5: 100 maximum cycles; 20 weight iterations; 40 lapse
iterations (replacing the sensory/lapse-five visit); 15 action, 15 WSLS, and
40 dynamic iterations. Weight optimization uses constrained SLSQP with exact
corner checks. Raw-coordinate visits use L-BFGS with max_iter=1 per API step,
strong-Wolfe search, history 10, and up to 20 line-search evaluations.

Block patience is five, cycle patience three, cumulative improvement threshold
1e-7 mean NLL, and stationarity tolerance 1e-5 using raw gradients and projected
weight gradients. Plateau without stationarity and reaching the cycle cap do
not count as convergence. Learning-rate saturation is reported separately.

Fixed histories are detached and cached per visit. Optimizing a history
parameter replays that history with gradients from session start. Zero-weight
history blocks are skipped; later weight visits may reactivate them. Overlapping
histories are allowed; weights can be unidentifiable without being penalized.

Three immutable protected checkpoints embed the exact saved source fits at
(a,b)=(1,0), (0,1), (0,0), retaining each source's own lapse pair. The final
checkpoint is selected by freshly recalculated training mean NLL across the
conditional path and these references:

\[
J_{returned}\le\min(J_{ExtendedAction},J_{ExtendedWSLS},J_{PureDynamic}).
\]

Working-run convergence and returned-checkpoint stationarity are reported
separately. The training reference guarantee is numerical, not a global-optimum
or held-out-performance guarantee. Tail occupancy follows M5's report policy;
state validity and normalization are always checked.

Every best valid complete checkpoint is retained. An evaluation or gradient
failure is recorded, stops conditional fitting, and produces a failed window
manifest with the retained fit and visit journal available for inspection.
It is never published as a resumable completed fit. Finite nonconvergence
without an evaluation failure is saved as complete with converged=false.
If verification of a visit fails, its attempted checkpoint and evaluated
candidates remain in the journal, fresh_mean_nll is null, and the last verified
working checkpoint is retained. If final score verification fails, the last
verified selected-checkpoint score is retained with
final_training_nll_recalculation_passed=false; the window is marked failed.

## Runner and outputs

Example for MC08:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window.py \
  --raw-data-root /home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior/SCHR_MC08 \
  --registry config/m5_pure_joint_dynamic_wslsHist_action_hist_v1.json \
  --threads 1
```

Matching configurations exist with _mc06, _mc07, and _yh24lg suffixes. YH24LG
uses the existing filename adapter, as other M5 runners do:

```bash
PYTHONPATH=src:scripts:extra_tools python -c \
'import run_yh24lg_m0; import run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window as runner; runner.main()' \
  --raw-data-root /home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior/YH24LG \
  --registry config/m5_pure_joint_dynamic_wslsHist_action_hist_v1_yh24lg.json
```

Source fits default to results_sliding_window; --source-results-dir selects an
alternate source base. Output defaults to
`results_sliding_window/M5_pure_joint_dynamic_wslsHist_action_hist/<mouse>/full_session_matched_v1/`.

The runner preserves M5's full fit, per-visit journals, source provenance,
reference-equivalence audit, initialization provenance, parameter history and
displacement, trial predictions, metrics, block audit, and fixed-parameter
allocation diagnostics. Exports contain no fitted sensory parameters or sensory
decision boundaries. Validation/test prediction follows training selection;
there is no separate session-prefix fine-tuning.

--resume skips only verified completed windows with matching input/code/settings
fingerprints and artifact/journal hashes. It does not continue interrupted
optimizer visits. --overwrite explicitly replaces selected new-model windows.
--window-id and --window-limit select windows; --maximum-cycles, --weight-steps,
--lapse-steps, --action-steps, --wsls-steps, --dynamic-steps are explicit recorded
budget overrides. Default execution is sequential with one Torch thread.

Compatibility: existing M5 runners fingerprint every Python file under src.
Adding this package changes those fingerprints, so their old completed-window
resume checks can become stale. Existing saved artifacts are not modified;
their fingerprint checks are not bypassed or rewritten.

## Verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
python -m pytest -q tests/test_m5_pure_joint_history.py tests/test_m5_pure_sources_and_runner.py
```

Tests compare all corners against actual source evaluators beyond the tail cap,
including saturated alphas; check independent recurrences, causal masks,
duration independence, shared-lapse equations, nine finite-difference gradients,
cache/full-replay gradients, resets, pooled objective and training-role guards.
They also check initialization ordering and lapse selection, immutable source
references, block isolation, zero-weight reentry, failure reporting, source
mismatch rejection, isolated outputs, and completed-window resume integrity.
