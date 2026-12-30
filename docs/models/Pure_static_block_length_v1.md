# Pure_static_block_length_v1 — equations (`learnRatio_learnStaticBlockSwitch_lapse`)

No sensory evidence. `M2_hmm_static_v1`
(`sensory_learnRatio_learnStaticBlockSwitch_lapse`) with its sensory readout
removed, exactly as `Pure_action_v1` relates to its sensory parent. The choice
probability is the believed probability that the current trial is long,
inferred from the three-state block belief (probability matching), mixed only
with the category-dependent lapse. It is also `Pure_dynamic_block_length_v1`
with the duration slope fixed at $b_h=0$.

## 1. Parameters (4 fitted coordinates)

```
(ell_short, ell_long, ah, delta0)
```

$$
\ell_{\text{short}}=\ell_{\max}\,\sigma(\tilde\ell_{\text{short}}),\quad
\ell_{\text{long}}=\ell_{\max}\,\sigma(\tilde\ell_{\text{long}}),\quad
a_h=\tilde a_h,\quad
\delta_0=\operatorname{softplus}(\tilde\delta_0)+\varepsilon
$$

Every transform is M2_hmm_static's own (`m0_sensory_v1.model.m2_parameters`).
Fixed constants are inherited from M2: $\ell_{\max}=1$, $\varepsilon=10^{-10}$,
first-long probability $q=0.5$, neutral hazard scale $1/2$.

## 2. Static prototypes (the learned ratio)

$$
\boldsymbol\theta=(\theta_N,\theta_S,\theta_L)=\big(0.5,\ \sigma(-\delta_0),\ \sigma(\delta_0)\big)
$$

Computed once per session, never updated. $\delta_0=\log 4$ gives θ = (0.5, 0.2, 0.8).

## 3. Constant hazard and transition matrix

$$
h_B=\sigma(a_h),\qquad h_N=\tfrac12 h_B
$$

Rows are trial $t$, columns trial $t+1$, order $(N,S,L)$ — M1/M2's unchanged
`constant_hazard_transition_matrix`:

$$
T=\begin{pmatrix}
1-h_N & (1-q)\,h_N & q\,h_N\\
0 & 1-h_B & h_B\\
0 & h_B & 1-h_B
\end{pmatrix}
$$

Switches are S↔L only; neutral is never re-entered. Implied mean block
duration $1/h_B$ (neutral $2/h_B$).

## 4. Belief and session reset

$\xi_t\in\Delta^2$ over $(N,S,L)$; there is no run-length dimension. Every
session starts at $\xi_1=(1,0,0)$.

## 5. Per-trial recursion (predict → score → update → transition)

$$
\pi_t=\xi_t\cdot\boldsymbol\theta,\qquad
\epsilon_t=\ell_{\text{long}}\,\mathbf 1(C_t=1)+\ell_{\text{short}}\,\mathbf 1(C_t=0),\qquad
p_t=(1-\epsilon_t)\,\pi_t+\tfrac{\epsilon_t}{2}
$$

$$
\mathrm{NLL}_t=-\big[A_t\log\tilde p_t+(1-A_t)\log(1-\tilde p_t)\big],\qquad
\tilde p_t=\operatorname{clip}(p_t,10^{-12},1-10^{-12})
$$

Feedback update (valid feedback only, true category $C_t$, same $\theta$):

$$
\xi_t^{+}(z)=\frac{\theta_z^{C_t}(1-\theta_z)^{1-C_t}\,\xi_t(z)}{\sum_{z'}\theta_{z'}^{C_t}(1-\theta_{z'})^{1-C_t}\,\xi_t(z')}
$$

Invalid feedback keeps $\xi_t^+=\xi_t$. Transition, skipped after the last
trial: $\xi_{t+1}=\xi_t^{+}T$, then renormalized (M2's own order of operations).

## 6. Masks

- **Likelihood:** valid binary choice **and** finite binary current category
  (the pure-model gate of `Pure_action_v1`/`Pure_dynamic_block_length_v1`).
  Duration is never read. On MC06, MC07, MC08, and YH24LG this selects exactly
  the same trials as M2's duration-and-choice gate.
- **Emission update:** valid feedback only, independent of choice validity.
- **Transition:** always applied between consecutive trials.
- True block labels and true run lengths never enter prediction or fitting.

## 7. Objective

$$
\mathcal L=\frac{\sum_{s\in\text{train}}\sum_{t\in V_s}\mathrm{NLL}_{s,t}}{\sum_{s}|V_s|}
$$

pooled over trials (`pooled_trials`), minimized over the raw 4-vector in
float64 — the same clipped Bernoulli objective as every other model.

## 8. Exact identities (tested)

1. $\pi_t$, $\xi_t^\pm$, the emission normalizer, the prototypes, and the
   hazard equal `M2_hmm_static_v1`'s **bit for bit** at the same
   $(\ell,a_h,\delta_0)$ for any $(w,s_0,\kappa)$.
2. $p_t$ and the NLL equal `Pure_dynamic_block_length_v1`'s at $b_h=0$
   (to $10^{-12}$, on sessions longer than its 65-trial cap): Pure_static is
   nested in both Pure_dynamic and M2_hmm_static.
3. $\delta_0\to 0$ gives $p_t\equiv 0.5$.
4. $p_t$ lies between $\pi_t$ and 0.5, and $\pi_t\in[\sigma(-\delta_0),\sigma(\delta_0)]$:
   the choice readout follows the inferred block. A high hazard can switch
   that inferred block between consecutive trials and therefore predict
   alternation; there is no separate action-alternation parameter.

## 9. Optimization, starts, convergence

- **Starts:** 8. Start $i$ copies $(\ell_{\text{short}},\ell_{\text{long}},a_h,\delta_0)$
  from `M2_hmm_static_v1` start $i$ unchanged, dropping $(w,s_0,\kappa)$
  (`config/initializations/pure_static_block_length_v1_starts.json`; every start
  has $\delta_0=\log 4$ and one of M1's eight hazards). The registry verifies
  every row against M2's checksummed table.
- **Optimizer:** L-BFGS, strong-Wolfe line search, 250 steps, lr 1.0,
  history 10, 20 evaluations per step, `tolerance_grad` 1e-9,
  `tolerance_change` 1e-12. Adam and hybrid remain available. Best fresh
  training NLL is the checkpoint.
- **Convergence:** M2_hmm_static's seven checks with M2's own meaning
  (`finite_objective`, `finite_parameters`, `finite_gradients`,
  `small_gradient_norm`, `stable_fresh_training_nll`,
  `no_parameter_transform_errors`, `no_probability_normalization_errors`;
  any optimizer exception fails the last two). There is no tail check: the
  model has no run-length cap. The registry rejects any tolerance or check
  that differs from M2's.
- **Winner:** lowest recalculated best training NLL among converged starts;
  M2's near-equal tolerance (1e-6), ridge threshold (0.25), and distance
  scales for these coordinates `[0.2, 1.0, 2.0, 1.5]`, all verified at load.
- **Sliding windows:** chronological 9 train / 3 validation / 1 test,
  `full_session_matched` (the runner's default). 8 parallel start processes
  per window; 4 windows at once × 1 thread = 32 CPUs. No-winner windows are
  saved as `status=no_winner` and the run continues (as in Pure_dynamic).
- **Single session:** each test session is initialized from its matched
  window winner, moved inside open bounds only when a value sits exactly on a
  boundary (M2's shared `clamp_fine_tune_initialization`), fine-tuned on its
  prefix, and scored on its final two blocks with the belief carried
  continuously from the prefix. Non-converged fine-tunes are saved but marked
  `ineligible` and excluded from pooled single-session figures (as in
  Pure_dynamic).
- **Resume:** saved fits are reused only when the active optimizer phases,
  budgets, learning rates, and L-BFGS controls match the request, in addition
  to the registry/source checks. Single-session fits also require the same
  starting parameters. `--single-only` rejects rolling results whose optimizer
  settings differ from the request.
  It also rejects rolling results with a stale registry or a mismatched
  recorded source fingerprint before using their winners or pooled figures.
  As in rolling resume, a legacy manifest without a source fingerprint
  cannot be retrospectively verified and retains the existing shared policy.

Mean-duration diagnostics do not clamp the fitted hazard. If the hazard
rounds to zero, or its reciprocal exceeds the finite float range, the mean
duration is unbounded or unrepresentable: fit/summary JSON uses `null`, and
duration columns in prediction CSVs contain missing values. These diagnostics
do not change convergence or winner eligibility.

Legacy initialization aggregation keeps M2's original arithmetic for
interior probabilities. When an averaged hazard or prototype rounds to 0 or
1, it recovers the mean's finite logit from log probabilities, preserving
the probability-scale averaging rule without imposing a new fitted bound.

## 10. Identifiability diagnostic

Opt-in `--identifiability-grid-points N`: M2_hmm_static's own fixed-other
$(a_h,\delta_0)$ slice ($a_h\pm2$, $\delta_0\pm1.25$ with a $10\varepsilon$
floor). Grid points replace only those two raw coordinates; the lapse raw
values are kept bit for bit, so saturated lapses are preserved. Expect a
partial lapse/$\delta_0$ trade-off: with equal lapses
$p_t=0.5+(1-\ell)(\pi_t-0.5)$, so a larger lapse and a smaller $\delta_0$
both pull $p_t$ toward 0.5; they separate only through $\delta_0$'s effect on
belief updating and through unequal lapses.

## 11. Implementation

`src/pure_static_block_length_v1/`, `src/pure_static_block_length_sliding_window_v1/`,
`scripts/run_pure_static_block_length_sliding_window.py`, driver
`scripts/run_pure_static_block_length.sh` (YH24LG is dispatched through
`extra_tools/run_yh24lg_expanded.py pure_static` for its filename adapter).
Configs: `config/pure_static_block_length_v1{,_mc06,_mc07,_yh24lg}.json` (MC08
is the base, as for the parent). Tests: `tests/test_pure_static_block_length_model.py`
and `tests/test_pure_static_block_length_regressions.py`.
