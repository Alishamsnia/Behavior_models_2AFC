"""Load and audit the saved fits of the five single models for six mice.

The single models were written by the older sliding-window workflow: their window manifests carry no
artifact checksums, no 'converged'/'termination_reason' and fit_result.json has no 'fit_eligible'.
read_window below therefore does every check of post_analysis.m5_unit_l2_kmeans.data.read_window
(manifest status/identity, split membership, leakage, NLL recomputed from saved probabilities, saved
split and test-session metrics) except the stored-checksum comparison; the SHA-256 of every artifact
read is still recorded, and fit status comes from the single winning start in fit_result.json.
Windows whose winner was forced (best training NLL, not converged) are kept, as in Figure 25, and flagged.
Only paired held-out test losses enter the gains, on the trials evaluated by all five models.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import BytesIO
import json

import numpy as np
import pandas as pd

from post_analysis.m5_unit_l2_kmeans.data import (  # noqa: F401
    IDENTITY, IDS, LOSS, PROB, PROB_EPS, RAW_ROOT, REPO, SORT, SPLITS)
from post_analysis.zero_anchored_ward.data import binary_flags
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import COUNTS, RESULTS, window_paths  # noqa: F401
from .core import FEATURES, KEYS, LN2, MODELS

REFERENCE = MODELS[0]
SELECTION = {'winner_selected', 'winner_selected_from_converged_training_objectives', 'training_only_winner_selected',
             'forced_best_training_nll_not_converged'}


def read_window(folder, model, subject, window, sources):
    manifest_path = folder / 'window_manifest.json'
    payload = manifest_path.read_bytes()
    manifest = json.loads(payload)
    sources[str(manifest_path.resolve())] = hashlib.sha256(payload).hexdigest()
    for field, expected in {'status': 'complete', 'model_id': model, 'mouse_id': subject,
                            'window_id': window, 'workflow': 'full_session_matched'}.items():
        if manifest.get(field) != expected:
            raise ValueError(f'{manifest_path}: unexpected {field}={manifest.get(field)!r}')

    def artifact(name):
        path = folder / name
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        stored = manifest.get('artifact_sha256', {}).get(name)
        if stored is not None and stored != digest:
            raise ValueError(f'Artifact checksum mismatch: {path}')
        sources[str(path.resolve())] = digest
        return contents

    fit = json.loads(artifact('fit_result.json'))
    winners = [run for run in fit.get('runs', []) if run.get('start_id') == fit.get('winner_start_id')]
    if (fit.get('model_id') != model or fit.get('mouse_id') != subject or len(winners) != 1
            or fit.get('winner_start_id') != manifest.get('winner_start_id')
            or fit.get('selection_status') not in SELECTION or winners[0].get('exception_message')):
        raise ValueError(f'Ineligible or failed fit: {folder} ({fit.get("selection_status")})')
    winner = winners[0]
    if not np.isfinite(winner.get('recalculated_best_training_mean_nll') or np.nan):
        raise ValueError(f'Non-finite winning training NLL: {folder}')
    manifest = dict(manifest, converged=bool(winner.get('converged')), termination_reason=winner.get('termination_reason'),
                    selection_status=fit['selection_status'],
                    forced=fit['selection_status'] == 'forced_best_training_nll_not_converged')

    trials = pd.read_csv(BytesIO(artifact('trial_predictions.csv')), float_precision='round_trip',
                         usecols=lambda c: c in IDENTITY + ['model_id', 'model_evaluated', PROB, LOSS]
                         or c.startswith('fitted_'))
    trials = trials.sort_values(SORT).reset_index(drop=True)
    trials['model_evaluated'] = binary_flags(trials.model_evaluated)
    # The older trial export has no model_id column; identity is checked via the manifest and fit_result.
    if not trials.mouse_id.eq(subject).all() or ('model_id' in trials and not trials.model_id.eq(model).all()):
        raise ValueError(f'Trial export identity mismatch: {folder}')
    if trials.duplicated(['session_id', 'source_trial_index']).any() or trials.duplicated(
            ['session_id', 'trial_index']).any():
        raise ValueError(f'Duplicate trial: {folder}')
    if set(trials.split_role) != set(SPLITS):
        raise ValueError(f'Unexpected split role: {folder}')
    expected_sessions = [manifest['training_session_ids'], manifest['validation_session_ids'],
                         [manifest['test_session_id']]]
    expected_ranks = [manifest['training_ranks'], manifest['validation_ranks'], [manifest['test_rank']]]
    for split, sessions, ranks in zip(SPLITS, expected_sessions, expected_ranks, strict=True):
        observed = set(trials.loc[trials.split_role.eq(split), ['session_id', 'chronological_rank']]
                       .itertuples(index=False, name=None))
        if observed != set(zip(sessions, ranks, strict=True)):
            raise ValueError(f'Manifest split mismatch: {folder}/{split}')
    if trials.groupby('session_id').split_role.nunique().ne(1).any():
        raise ValueError(f'Session split leakage: {folder}')

    evaluated = trials.loc[trials.model_evaluated]
    y = evaluated.choice_long.to_numpy(float)
    p = evaluated[PROB].to_numpy(float)
    nll = evaluated[LOSS].to_numpy(float)
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or not np.isfinite(nll).all() or (
            (p < 0) | (p > 1)).any():
        raise ValueError(f'Invalid evaluated choices, probabilities or losses: {folder}')
    p = np.clip(p, PROB_EPS, 1 - PROB_EPS)
    np.testing.assert_allclose(nll, -y * np.log(p) - (1 - y) * np.log1p(-p), atol=1e-9, rtol=1e-8, err_msg=str(folder))

    saved = pd.read_csv(BytesIO(artifact('split_and_session_metrics.csv')), float_precision='round_trip')
    audit = []
    for split in SPLITS:
        e = evaluated.loc[evaluated.split_role.eq(split), LOSS]
        row = saved.loc[saved.session_id.eq('ALL_SESSIONS') & saved.split_role.eq(split)]
        if e.empty or len(row) != 1 or row.valid_trial_count.iloc[0] != len(e):
            raise ValueError(f'Split metrics count mismatch: {folder}/{split}')
        np.testing.assert_allclose(e.mean(), row.mean_nll.iloc[0], atol=1e-10, rtol=1e-9, err_msg=f'{folder}/{split}')
        audit.append(dict(subject=subject, window_id=window, model=model, split=split, n_trials=len(e),
                          reconstructed_mean_nll=e.mean(), matched=True, selection_status=fit['selection_status'],
                          checksum_in_manifest='artifact_sha256' in manifest))
    test_summary = saved.loc[saved.session_id.eq(manifest['test_session_id']) & saved.split_role.eq('test')]
    if len(test_summary) != 1 or test_summary.valid_trial_count.iloc[0] != audit[-1]['n_trials']:
        raise ValueError(f'Test session summary count mismatch: {folder}')
    np.testing.assert_allclose(audit[-1]['reconstructed_mean_nll'], test_summary.mean_nll.iloc[0],
                               atol=1e-10, rtol=1e-9, err_msg=f'{folder}/test session')
    return trials, manifest, audit


def collect(results=RESULTS, jobs=len(COUNTS)):
    """One process per mouse. Returns raw (one row per held-out session, sorted by subject then test rank),
    gains, test trials, audits and sources (same structure as the five-feature run)."""
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        parts = list(pool.map(_collect_subject, [results]*len(COUNTS), COUNTS))
    rows, test_trials, audits, paired_rows, paired_audits = [], [], [], [], []
    sources = {}
    for part in parts:
        for collected, new in zip((rows, test_trials, audits, paired_rows, paired_audits), part[:5]):
            collected.extend(new)
        sources.update(part[5])
    raw = pd.DataFrame(rows).sort_values(['subject', 'test_rank']).reset_index(drop=True)
    if raw.duplicated(KEYS).any() or len(raw) != sum(COUNTS.values()):
        raise ValueError(f'Expected {sum(COUNTS.values())} unique mouse/test-session pairs')
    return (raw, raw[list(FEATURES)].to_numpy(float), pd.concat(test_trials, ignore_index=True),
            pd.DataFrame(audits), pd.DataFrame(paired_audits), pd.concat(paired_rows, ignore_index=True), sources)


def _collect_subject(results, subject):
    count = COUNTS[subject]
    rows, test_trials, audits, paired_rows, paired_audits = [], [], [], [], []
    sources = {}
    paths = {model: window_paths(results, model, subject) for model in MODELS}
    for window in range(1, count + 1):
        reference = None
        record = dict(subject=subject, window_id=window)
        tests = {}
        for model in MODELS:
            path = paths[model][window]
            trials, manifest, audit = read_window(path, model, subject, window, sources)
            audits.extend(audit)
            if reference is None:
                reference = trials[IDENTITY].copy()
            else:
                pd.testing.assert_frame_equal(reference, trials[IDENTITY], check_dtype=False,
                                              check_exact=False, rtol=0, atol=1e-12, obj=str(path))
            tests[model] = trials.loc[trials.split_role.eq('test')].reset_index(drop=True)
            for value in audit:
                record[f'{value["split"]}_nll__{model}'] = value['reconstructed_mean_nll']
            record[f'converged__{model}'] = manifest['converged']
            record[f'termination__{model}'] = manifest['termination_reason']
            record[f'forced__{model}'] = manifest['forced']
            for column in trials.filter(regex='^fitted_'):
                values = trials[column].drop_duplicates()
                if len(values) != 1:
                    raise ValueError(f'Fitted parameter varies across trials: {path}/{column}')
                record[f'param__{model}__{column.removeprefix("fitted_")}'] = values.iloc[0]

        ref = tests[REFERENCE]
        record.update(session_id=ref.session_id.iloc[0], test_rank=int(ref.chronological_rank.iloc[0]))
        masks = pd.DataFrame({model: tests[model].model_evaluated for model in MODELS})
        common = masks.all(axis=1)
        if not common.any():
            raise ValueError(f'No shared evaluated trials: {subject}/{window}')
        paired = ref.loc[:, ['session_id', 'trial_index', 'source_trial_index', 'block_index']].copy()
        paired = paired.assign(subject=subject, window_id=window, test_rank=record['test_rank'],
                               common_evaluated=common)
        for model in MODELS:
            paired[f'evaluated__{model}'] = masks[model]
            paired[f'loss__{model}'] = tests[model][LOSS].where(masks[model])
            record[f'nll__{model}'] = tests[model].loc[common, LOSS].mean()
            paired_audits.append(dict(**{key: record[key] for key in IDS}, model=model,
                                      n_test_rows=len(ref), model_evaluated=int(masks[model].sum()),
                                      common_evaluated=int(common.sum()),
                                      excluded_from_model=int((masks[model] & ~common).sum()),
                                      common_mean_nll=record[f'nll__{model}']))
        for feature, model in zip(FEATURES, MODELS, strict=True):
            delta = (LN2 - tests[model][LOSS]).where(common)       # gain over a random (p = 0.5) choice
            paired[feature] = delta
            record[feature] = delta.mean()
            np.testing.assert_allclose(record[feature], LN2 - record[f'nll__{model}'], atol=1e-12, rtol=0)
        rows.append(record)
        paired_rows.append(paired)
        test_trials.append(ref[IDENTITY + ['model_evaluated', PROB, LOSS]].assign(
            subject=subject, window_id=window, common_evaluated=common))
    print(f'Audited {subject}: {count} test sessions across all {len(MODELS)} single models', flush=True)
    return rows, test_trials, audits, paired_rows, paired_audits, sources
