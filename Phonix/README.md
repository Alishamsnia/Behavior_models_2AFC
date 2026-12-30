# Phonix — complete-session cohort, fitted on Phoenix (PACE), analysed locally

Prepared 2026-12-22. **Nothing has been pushed or submitted.**

## Rules

- Only **sliding-window** fits run on Phoenix. Single-session fits are out of scope.
- **No existing code or config is changed.** Everything for this cohort lives in this folder:
  new configs, adapters and dispatchers. The model runners in `scripts/` and the code in
  `src/` run unchanged, so the `src` resume fingerprint is identical on both machines.
- Everything after fitting runs **on this machine**: forcing no-winner windows, figures and
  comparisons. Results are copied back with every start file.
- The same model + mouse must never run twice at once, on any machine. `submit.sh` refuses
  duplicates.
- Slurm notifications (job end or failure) go to alishamsniaaa@gmail.com.
- Results: `results_sliding_window_phonix/` here (MC16 copied in from `results_sliding_window/`),
  and `~/scratch/phonix/results_sliding_window_phonix/` on Phoenix.

## Cohort

The user's lists are `config/subjects/<mouse>_complete_sessions_20261222.json`.
Opto trials are ordinary trials: the loader records `opto_tag`, but no model code reads it.

| Mouse | Sessions | Windows | Notes |
|---|---|---|---|
| MC06 | 137 | 125 | |
| MC07 | 141 | 129 | |
| MC08 | 141 | 129 | MC06's configs used as the template (identical settings) |
| MC15 | 21 | 9 | New mouse. 3 LChR2 V_1 sessions + 18 "202606"-format sessions (new MC15 adapter) |
| MC17 | 29 | 17 | |
| YH24LG | 42 | 30 | |
| MC16 | 78 | 66 | **Not refitted**: the complete list equals the previous one. All 17 models were copied from `results_sliding_window/` |

Per-mouse audit details (trials, split counts, task moments, block P(long), contingency coding)
are in `cohort_summary.json`. Task moments are re-estimated from all listed sessions, as
was done for MC16/MC17. For MC06/07/08/MC17 they change, because the added sessions
used wider ISI sets.

## Models (the user's numbering)

| # | Model | Results folder (`model_id`) | Stage | Needed by |
|---|---|---|---|---|
| D | sensory + internal bias (**donor**) | M0_sensory_v1 | 1 | 9, 11–16 |
| 1 | sensory, no internal bias | M0_sensory_v1_kappa_fixed_1 | 1 | – |
| 2 | internal bias only | Pure_bias_v1 | 1 | – |
| 3 | WSLS history | Extended_WSLS_v1 | 1 | 10 |
| 4 | action history | Extended_action_v1 | 1 | 10 |
| 5 | dynamic | Pure_dynamic_block_length_v1 | 1 | 10 |
| 6 | sensory + action history | M1_action_kernel_v1 | 1 | 9, 11–16 |
| 7 | sensory + WSLS history | M1_stimulus_kernel_v1 | 1 | 9, 11–16 |
| 8 | sensory + dynamic | M2_dynamic_block_length_v1 | 1 | 9, 11–16 |
| 9 | full joint | M5_joint_dynamic_wslsHist_action_hist | 2 | |
| 10 | full, no sensory | M5_pure_joint_dynamic_wslsHist_action_hist | 2 | |
| 11 | full, no action history | M5_joint_dynamic_wslsHist | 2 | |
| 12 | full, no WSLS history | M5_joint_dynamic_action_hist | 2 | |
| 13 | full, no dynamic | M5_joint_wslsHist_action_hist | 2 | |
| 14 | full, no internal bias | M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1 | 2 | |
| 15 | full, no short lapse | M5_joint_dynamic_wslsHist_action_hist_no_short_lapse | 2 | |
| 16 | full, no long lapse | M5_joint_dynamic_wslsHist_action_hist_no_long_lapse | 2 | |

## Dynamic models: sigmoid hazard (checked)

Models 5 and 8 resolve to `Pure_dynamic_block_length_v1` and `M2_dynamic_block_length_v1`.
Both base configs declare `hazard = biased_sigmoid_ah_plus_bh_times_minR65_minus_23_with_tied_neutral_half_hazard`
(hazard = sigmoid(ah + bh·(min(R,65) − 23)), tied neutral half hazard).

## Phoenix limits that shape the plan (measured 2026-12-22, test-only, nothing submitted)

- **At most 32 CPUs per job.** Nodes larger than 32 CPUs are not available to `gts-fnajafi3`.
  Every stage-1 runner except M0 also caps at 32 (window workers × 8 starts). 24 CPUs
  started at once on inferno; 32 waited about 14 h. **Use 24 CPUs = 3 windows × 8 starts.**
- **More speed comes from more jobs, not bigger jobs:** `submit.sh stage1 ... --parts K` splits
  one model × mouse into K jobs with disjoint interleaved windows (`--window-set k/K`).
  The split fits are byte-identical to an unsplit run (checked on MC15 M0).
  After all K parts finish, run `python Phonix/tools/run_model.py MOUSE KEY --finalize` once,
  locally after `pull.sh`, for the global figures. It refuses to run unless every window is complete.
- **Inferno budget:** the group limit allows about 23–28k CPU-hours. The whole plan needs about
  50k (stage 1) + 11k (stage 2) CPU-hours of fitting, so inferno cannot pay for everything.
- **embers** is free, with 8 h per job, 50 running jobs and preemption. An interrupted window
  restarts its 8 starts; complete windows are skipped on resubmission.

## Efficient run plan: dependency-driven and pipelined by mouse

```
stage 1 (Phoenix) ─ D,1..8 ─► pull ─► force no-winner (LOCAL) ─► push sources ─► stage 2 (Phoenix) ─ 9..16 ─► pull ─► prune
```

1. **Push once**: `push.sh --data`.
2. **Stage 1, free queue first.** Submit every model × mouse on **embers**, 24 CPUs, `--time 8:00:00`,
   split with `--parts` (table below). Resubmit the same command after each 8 h job ends;
   resume skips finished windows. Expected: about 84% of the stage-1 work (all of models
   D, 1–5, and most windows of 6–8) finishes on embers at no cost.
3. **Long windows go to inferno.** A window still unfinished after two embers attempts
   (sensory + history tails: mostly 7–14 h, up to about 73 h on Phoenix) is resubmitted with the same
   `--parts K` on **inferno** with Codex's limits (6, 7: `10-00:00:00`; 8: `8-00:00:00`).
   Expected about 177 windows, about 14k CPU-hours, which fits the budget.
   Alternatively, run a window set on this machine (`run_model.py ... --window-set k/K`)
   **only** if that set is not queued on Phoenix.
4. **Pipeline by mouse, smallest first: MC15 → MC17 → YH24LG → MC06/07/08.**
   When a mouse's 7 sources (D, 3, 4, 5, 6, 7, 8) are complete: `pull.sh` →
   `force_best.py list/stage/install` → `push_results.sh MOUSE --go` →
   `submit.sh stage2 MOUSE <key>` for 9–16 (1 CPU per window, array). Model 10 needs only
   3, 4 and 5, so it can start early. Stage 2: embers first as well, then inferno (3 days)
   for windows still unfinished.

### Stage-1 splits (24 CPUs per job; window times = local × 1.6)

| Model | MC06 | MC07 | MC08 | MC15 | MC17 | YH24LG | Window mean / max (h) |
|---|---|---|---|---|---|---|---|
| D, 1, 2 | 1 | 1 | 1 | 1 | 1 | 1 | < 0.1 |
| 3 WSLS | 3 | 3 | 3 | 1 | 1 | 1 | 0.45 / 1.3 |
| 4 action | 5 | 5 | 5 | 1 | 1 | 2 | 0.9 / 3.0 |
| 5 dynamic | 6 | 6 | 6 | 1 | 1 | 3 | 1.3 / 3.9 |
| 6 sens + action | 10 | 10 | 10 | 3 | 4 | 8 | 4.4 / 13.5 |
| 7 sens + WSLS | 10 | 10 | 10 | 3 | 4 | 10 | 4.5 / 13 (one YH24LG window: 73 h) |
| 8 sens + dynamic | 10 | 10 | 10 | 3 | 4 | 6 | 3.4 / 13 |

Total: about 210 jobs. With embers' 50-running cap, they run in waves; the order above
(MC15/MC17/YH24LG first, then 6/7/8 for the large mice) keeps the slow sources moving first.

### Example commands (dry unless `--go`)

```
bash Phonix/cluster/submit.sh stage1 MC15 sensory_action --parts 3 --qos embers --time 8:00:00
bash Phonix/cluster/submit.sh stage1 MC06 sensory_wsls  --parts 10 --qos inferno --time 10-00:00:00
python Phonix/tools/run_model.py MC06 sensory_wsls --finalize        # local, after pull
```

## Capacity (scratch quota: 15 TB and **1,000,000 files**; currently 57k files, 2.3 GB = environment)

| | Files | Size |
|---|---|---|
| Stage 1, all 6 mice | ~165k | ~47 GB |
| Stage 2, all 6 mice | ~601k | ~39 GB |
| Raw data (6 mice) | ~1k | ~2.6 GB |
| **Everything at once** | **~825k incl. env** | **~90 GB** |

The number of jobs is limited by the queue (embers: 50 running; inferno: 500 submitted, and
the CPU-hour budget), not by storage. The file count reaches about 82% of the quota at most;
`prune.sh` removes a model × mouse on Phoenix after a verified local copy.

## Files

- `tools/phonix_adapters.py`: imports the existing MC16/MC17 and YH24LG adapters unchanged,
  and adds MC15's 202606 files using the **same** `convert_202606` and ISI bypass.
- `tools/prepare_cohort.py`: audit → split → task moments → configs (the MC16/MC17 recipe).
  Idempotent; refuses to change a file that already exists.
- `tools/validate_cohort.py`: every config loads with its own loader in a spawned process;
  the windows use exactly the listed sessions.
- `tools/run_model.py`: one model × mouse (stage 1) or one window (stage 2). `--print`
  shows the runner command.
- `tools/force_best.py`: the local no-winner forcing step on `results_sliding_window_phonix/`.
- `tools/phonix_models.py`: the model table above.
- `config/`: generated configs, splits, session lists and byte-identical start tables.
- `cluster/`: `push.sh`, `pull.sh`, `push_results.sh`, `prune.sh`, `submit.sh`, `status.sh`
  (everything that sends or deletes is dry unless `--go`), `stage1.sbatch`, `stage2.sbatch`.
