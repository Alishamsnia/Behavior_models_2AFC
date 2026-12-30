# Pure_dynamic_block_length_v1 — equations (`learnRatio_learnDynamicBlockSwitch_lapse`)

No sensory evidence. `M2_dynamic_block_length_v1`
(`sensory_learnRatio_learnDynamicBlockSwitch_lapse`) with its sensory readout
removed, exactly as `Pure_action_v1` relates to its sensory parent. The choice
probability is the believed probability that the current trial is long,
inferred from the block/run-length belief (probability matching), mixed only
with the category-dependent lapse.

## 1. Parameters (5 fitted coordinates)

```
(ell_short, ell_long, ah, delta0, bh)
```

$$
\ell_{\text{short}}=\ell_{\max}\,\sigma(\tilde\ell_{\text{short}}),\quad
\ell_{\text{long}}=\ell_{\max}\,\sigma(\tilde\ell_{\text{long}}),\quad
a_h=\tilde a_h,\quad
\delta_0=\operatorname{softplus}(\tilde\delta_0)+\varepsilon,\quad
b_h=\operatorname{softplus}(\tilde b_h)+\varepsilon
$$

Every transform is the parent's own. The fixed constants are inherited from
the parent: $\ell_{\max}=1$, run-length center $c=23$, maximum represented
run length $R_{\max}=65$, first-long probability $q=0.5$, neutral hazard
scale $1/2$.

## 2. Static prototypes (the learned ratio)

$$
\boldsymbol\theta=(\theta_N,\theta_S,\theta_L)=\big(0.5,\ \sigma(-\delta_0),\ \sigma(\delta_0)\big)
$$

Computed once per session, never updated. $\delta_0=\log 4$ gives θ = (0.5, 0.2, 0.8).

## 3. Duration-dependent hazard

$$
h_B(r)=\sigma\!\big(a_h+b_h\,(r-23)\big),\qquad h_N(r)=\tfrac12\,h_B(r),\qquad r\in\{1,\dots,65\}
$$

## 4. Joint belief and session reset

$\xi_t(z,r)$ over $z\in\{N,S,L\}$, $r\in\{1,\dots,65\}$; $r=65$ represents
$R\ge 65$. Every session starts at $\xi_1(N,1)=1$.

## 5. Per-trial recursion (predict → score → update → transition)

$$
b_t(z)=\sum_{r}\xi_t(z,r),\qquad \pi_t=\sum_z b_t(z)\,\theta_z
$$

$$
\epsilon_t=\ell_{\text{long}}\,\mathbf 1(C_t=1)+\ell_{\text{short}}\,\mathbf 1(C_t=0),\qquad
p_t=(1-\epsilon_t)\,\pi_t+\tfrac{\epsilon_t}{2}
$$

$$
\mathrm{NLL}_t=-\big[A_t\log\tilde p_t+(1-A_t)\log(1-\tilde p_t)\big],\qquad
\tilde p_t=\operatorname{clip}(p_t,10^{-12},1-10^{-12})
$$

Feedback update (valid feedback only, true category $C_t$):

$$
e_t(z)=\theta_z^{\,C_t}(1-\theta_z)^{1-C_t},\qquad
\xi_t^{+}(z,r)=\frac{e_t(z)\,\xi_t(z,r)}{\sum_{z',r'}e_t(z')\,\xi_t(z',r')}
$$

Capped-tail HSMM transition (shared kernel `m0_sensory_v1.model.capped_tail_hsmm`),
skipped after the last trial: survival increments $r$ (the tail bin absorbs);
switch mass $s_z=\sum_r h_z(r)\,\xi_t^{+}(z,r)$ enters $r=1$ with
$\xi_{t+1}(S,1)=(1-q)s_N+s_L$, $\xi_{t+1}(L,1)=q\,s_N+s_S$, $\xi_{t+1}(N,1)=0$
(neutral is never re-entered); then renormalize.

## 6. Masks

- **Likelihood:** valid binary choice **and** finite binary current category.
  Duration is never read (as in `Pure_action_v1`).
- **Emission update:** valid feedback only, independent of choice validity.
- **Transition:** always applied between consecutive trials.
- True block labels and true run lengths never enter prediction or fitting.

## 7. Objective

$$
\mathcal L=\frac{\sum_{s\in\text{train}}\sum_{t\in V_s}\mathrm{NLL}_{s,t}}{\sum_{s}|V_s|}
$$

pooled over trials, minimized over the raw 5-vector in float64.

## 8. Exact identities (tested)

1. $\pi_t$, $b_t$, run-length marginals, tail probability and emission
   normalizer equal `M2_dynamic_block_length_v1`'s at the same
   $(\ell,a_h,\delta_0,b_h)$ for **any** $(w,s_0,\kappa)$.
2. $b_h=0$ (via `with_explicit_bh(0.0)`) reproduces M2's constant-hazard prior
   and block belief on sessions longer than 65 trials.
3. $\delta_0\to 0$ gives $p_t\equiv 0.5$.
4. $p_t$ lies between $\pi_t$ and 0.5, and $\pi_t\in[\sigma(-\delta_0),\sigma(\delta_0)]$:
   the model follows the inferred block but cannot express alternation.

## 9. Optimization, starts, convergence (identical to the parent)

- **Starts:** 8. Start $i$ copies $(\ell_{\text{short}},\ell_{\text{long}},a_h,\delta_0,b_h)$
  from `M2_dynamic_block_length_v1` start $i$ unchanged, dropping $(w,s_0,\kappa)$
  (`config/initializations/pure_dynamic_block_length_v1_starts.json`; the
  registry verifies every row against the checksummed parent table).
- **Optimizer:** L-BFGS, strong-Wolfe line search, 250 steps, lr 1.0,
  history 10, 20 evaluations per step, `tolerance_grad` 1e-9,
  `tolerance_change` 1e-12. Adam and hybrid remain available. Best fresh
  training NLL is the checkpoint.
- **Convergence:** the parent's nine checks, including
  `no_probability_normalization_errors` and `tail_occupancy_acceptable`
  (mean pre-choice tail probability ≤ 0.01).
- **Winner:** lowest recalculated best training NLL among converged,
  tail-acceptable starts; distance scales `[0.2, 1.0, 2.0, 1.5, 0.2]`
  (the parent's scales for these coordinates).
- **Sliding windows:** chronological 9 train / 3 validation / 1 test,
  `full_session_matched` (the runner's default). 8 parallel start processes
  per window; 4 windows at once × 1 thread = 32 CPUs. No-winner windows are
  saved as `status=no_winner` and the run continues.
- **Single session:** each test session is initialized from its matched
  window winner, fine-tuned on its prefix, and scored on its final two blocks
  with the belief carried continuously from the prefix.
- **Resume:** saved fits are reused only when the active optimizer phases,
  budgets, learning rates, and L-BFGS controls match the request, in addition
  to the registry/source checks. Single-session fits also require the same
  starting parameters. `--single-only` rejects rolling results whose optimizer
  settings differ from the request; run the rolling stage with those settings
  first. Worker counts and unused optimizer-phase controls do not trigger refits.

## 10. Duration and identifiability diagnostics

Duration CSVs contain at most `maximum_duration` rows (default 5000). This is
an export limit, not a change to the model's infinite duration support. The
`remaining_probability_after_duration` column records the residual mass, and
the figure manifest includes per-state truncation metadata. Tables are never
renormalized to hide a tail beyond the export limit.

Means and quantiles use the complete geometric tail analytically. For tail
start $K=65$, $S_K=P(D\ge K)$, and frozen hazard $h_K$, the mean is
$\sum_{d=1}^{K-1}P(D\ge d)+S_K/h_K$. Log-survival calculations preserve tiny
hazards. A numerically zero hazard can imply infinite statistics; these are
exported as JSON `null`, with their names listed in `nonfinite_duration_statistics`.

Fixed and profiled identifiability grids transform only their selected
coordinates. All other raw coordinates retain their fitted values, including
lapses rounded to 0 or 1 and softplus values rounded to epsilon.

## 11. Implementation

`src/pure_dynamic_block_length_v1/`, `src/pure_dynamic_block_length_sliding_window_v1/`,
`scripts/run_pure_dynamic_block_length_sliding_window.py`, driver
`scripts/run_pure_dynamic_block_length.sh` (YH24LG is dispatched through
`extra_tools/run_yh24lg_expanded.py pure_dynamic` for its filename adapter). Configs:
`config/pure_dynamic_block_length_v1{,_mc06,_mc07,_yh24lg}.json` (MC08 is the
base, as for the parent). Tests: `tests/test_pure_dynamic_block_length_model.py`
and `tests/test_pure_dynamic_block_length_regressions.py`.
Nothing in the parent or any other model was modified.
