# M0 sensory model with kappa fixed at 1

| Model ID | Free parameters |
|---|---:|
| `M0_sensory_v1` (unchanged) | 5: w, s0, ell_short, ell_long, kappa |
| `M0_sensory_v1_kappa_fixed_1` | 4: w, s0, ell_short, ell_long |

Kappa is held at exactly 1, so the `-log(kappa)` term in the decision rule
is 0. The prior stays fixed at 0.5. The model can still produce a long/short
choice imbalance through the two lapse rates.

## Optimization: identical to M0

The model reuses M0's code unchanged. No file under `src/` is edited.

- **Starts:** M0's eight frozen starts with kappa set to 1
  (`config/initializations/m0_sensory_v1_kappa_fixed_1_starts.json`). The
  loader checks that w, s0, ell_short and ell_long match M0's table exactly.
- **Optimizer:** L-BFGS, the setting every M0 run used: 250 outer steps of one
  iteration each, learning rate 1, history 10, up to 20 evaluations per step,
  strong-Wolfe line search, tolerance_grad 1e-9, tolerance_change 1e-12.
  Adam and hybrid are also available, exactly as in M0.
- **Convergence, checkpoints and winner:** M0's rules unchanged. The run
  keeps its best training NLL. It counts as converged when the gradient norm
  is at most 1e-5, training NLL is stable over 25 steps (improvement
  tolerance 1e-8), and every value is finite. The winner is the converged
  start with the lowest recalculated training NLL. Validation never selects.
- **Workflow:** full-session matched 9/3/1 sliding windows. Each test session
  is then fine-tuned from its own window's winner (M0's runner, unchanged).

**How kappa is held at 1.** Every M0 objective evaluation goes through
`m0_sensory_v1.model.fit._objective`, the function behind each optimizer step,
checkpoint and convergence gradient. Importing
`model_extensions/m0_sensory_kappa_fixed_v1` wraps that function. For this
model only, it replaces the raw log(kappa) coordinate with a constant 0 before
M0's likelihood runs. As a result:

- the likelihood is M0's likelihood at kappa = 1, bit for bit;
- the gradient with respect to log(kappa) is exactly 0, so Adam and L-BFGS
  never move it;
- a stored log(kappa) that is not exactly 0 raises an error.

Every other model's objective goes through the wrapper unchanged. Spawned
workers install the wrapper automatically, because unpickling the
`FixedKappaRegistry` class imports the package.

## Files

| Path | Purpose |
|---|---|
| `model_extensions/m0_sensory_kappa_fixed_v1/` | registry, objective hook, resume fingerprint |
| `config/m0_sensory_v1_kappa_fixed_1{,_mc06,_mc07,_mc16,_mc17,_yh24lg}.json` | overlays on the frozen M0 configs (checksum-pinned) |
| `scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py` | runner (M0 runner + swaps); `check` and `verify` subcommands |
| `scripts/run_m0_sensory_kappa_fixed_1.sh` | per-mouse launcher |
| `tests/test_m0_sensory_kappa_fixed_1.py` | 31 tests |

Outputs go to `results_sliding_window/M0_sensory_v1_kappa_fixed_1/<MOUSE>/full_session_matched_v1/`
and `results_single_session/M0_sensory_v1_kappa_fixed_1/<MOUSE>/full_session_matched_v1/`.

## Running

```bash
bash scripts/run_m0_sensory_kappa_fixed_1.sh MC08 --check-only          # load + spawn checks only
bash scripts/run_m0_sensory_kappa_fixed_1.sh MC08                       # sliding windows only
bash scripts/run_m0_sensory_kappa_fixed_1.sh MC08 --with-single-session # windows + per-session fine-tuning
python scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py verify    # audit saved fits: kappa == 1
```

**One pool of 36 single-core workers for all mice** (recommended). Every
(mouse, window, start) is its own job. A free core takes the next start of any
window, and a window is finalized as soon as its 8 starts exist. Then each
mouse's launcher runs once to write the global figures and fine-tune sessions
with 36 workers. On MC17 the results were bit-identical to the normal runner.

```bash
nohup bash scripts/run_m0_sensory_kappa_fixed_1_flat_pool.sh > logs/flat_pool_m0_kappa_fixed/all.out 2>&1 &
```

Mice: MC06 MC07 MC08 MC16 MC17 YH24LG. The default is 4 windows x 8 starts
= 32 single-thread workers (`WINDOW_WORKERS`, `START_WORKERS`). Reruns resume.

## Resume and provenance

The resume fingerprint combines:

- the hash of `src/`;
- the hash of this package, both runner scripts and the subject adapters;
- the checksums of the overlay config, the start table and the split.

If the base M0 config or the start table changes, loading fails instead of
silently using different settings. Because the code lives outside `src/`,
adding it does not make other models' saved windows stale.

## Checks done

- **Equivalence:** at kappa = 1 the likelihood equals M0's exactly, and the
  four other gradients match bit for bit.
- **Data:** data preparation is identical to M0 for all six mice (sessions,
  source checksums, window counts).
- **Real run, MC17:** all 10 windows, 80 starts and 10 fine-tuned sessions
  converged with kappa = 1. Training NLL is at or above M0's in every window.
