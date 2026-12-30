# Full M5 with neutral internal decision bias

The shared `m5_joint_history_v1` implementation supports two specifications:

| Configuration mode | Model ID | Free parameters |
|---|---|---:|
| `free` (default when omitted) | `M5_joint_dynamic_wslsHist_action_hist` | 12 |
| `fixed_one` | `M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1` | 11 |

Fixed mode sets kappa to exactly 1, so the internal decision criterion's
`-log(kappa)` term is zero. Sensory noise, the two category-dependent lapse
rates, both history learning rates, dynamic-context parameters and the two
closed-simplex mixture weights remain fitted. Other mechanisms can still
produce biased choices; this specification removes kappa specifically.

## Shared equations and fitting policy

Both modes use the existing likelihood, Gaussian decision-region integration,
causal history updates, neutral session resets and capped-tail HSMM. There is
no copied model or fitter. Optimization still uses the same initialization,
initial weight grid, SLSQP weight updates, L-BFGS conditional blocks, patience,
tolerances, tail policy and maximum 100 cycles. The fixed sensory block has
four optimizer coordinates rather than five. There are no extra starts,
standalone refits, retries, penalties or final joint optimization.

The original ten-coordinate raw storage and twelve-column scientific export
are retained for compatibility. In fixed mode raw coordinate 4 is the immutable
constant `log(kappa)=0`; it is excluded from the optimizer and from stationarity
checks. Exported `fitted_kappa` is 1 and is marked fixed, not estimated. The
manifest lists eleven free parameters. Non-neutral fixed checkpoints and
cross-mode checkpoint/model combinations are rejected. Legacy checkpoints
without a mode tag retain free-mode semantics.

## Donor initialization and reference checks

Use the same four saved source winners for each window. Change only their
kappa coordinate when constructing fixed-mode initial and reference points.
Do not refit the source models or add starts from a previously optimized full
M5 fit.

The original donor probabilities and training losses are first checked using
the unchanged free model. This retains the existing protection against corrupt
source exports. The projected references are then checked against the parent
readout evaluated at kappa=1 and receive freshly calculated training losses.
The fixed model's fallback selection and reference guarantee use **only these
projected losses**, never the saved free-kappa donor scores.

`reference_equivalence.json` explicitly identifies the original donor audit;
fixed runs additionally write `reference_projection.json` containing the
original donor kappa, saved/replayed donor scores and projected scores. Those
scores may differ because projection changes the decision criterion. These
are diagnostics, not a kappa-contribution analysis.

## Configuration and execution

Existing registries remain unchanged and continue to select free mode. New
fixed-mode registries cover the default MC08 subject and MC06, MC07, MC16,
MC17 and YH24LG, with the same source registries and fitting settings as their
free counterparts. The fixed registry declares both its distinct model ID and
`"kappa_mode": "fixed_one"`; inconsistent identities are rejected.

Use the same runner, selecting the desired registry:

```bash
python scripts/run_m5_joint_dynamic_wslsHist_action_hist_sliding_window.py \
  --raw-data-root /path/to/raw/data \
  --registry config/m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1.json \
  --resume
```

The existing 9-training / 3-validation / 1-test full-session windows, independent
per-window initialization and complete trial timelines are unchanged. Only
training NLL selects checkpoints; validation and held-out test sessions are
scored after selection. No test data enter fitting.

Outputs are separated by model ID under `results_sliding_window/`. Resume
fingerprints include the registry, model settings and source code, and all
artifact checksums remain required. As before, source-code changes make older
fingerprints stale; checks are not weakened to resume an old run under changed
code. Free and fixed outputs cannot overwrite each other through this runner.

This extension implements the model only. It does not calculate g_kappa or
modify existing comparison reports or saved fits.
