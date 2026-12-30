"""Load and audit the saved fits: 4 standalone models (clustering input) and the 5 M5 models
(behavior timeline, annotations and cross-run session check). 9 x 128 windows."""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from post_analysis.zero_anchored_ward.data import binary_flags, has_negative_array
from .core import FEATURES, KEYS, M5_FEATURES, M5_FULL, M5_MODELS, M5_REDUCED, STANDALONE

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / 'results_post_analysis/expanded_model_comparison'
RAW_ROOT = REPO.parents[1] / 'Behavior/New_version'
COUNTS = {'MC06': 32, 'MC07': 30, 'MC08': 30, 'YH24LG': 36}
SUBJECTS = tuple(COUNTS)
IDS = ['subject', 'window_id', 'test_rank', 'session_id']
SORT = ['chronological_rank', 'session_id', 'source_trial_index']
IDENTITY = SORT + [
    'mouse_id', 'trial_index', 'split_role', 'choice_long', 'category_long',
    'duration_s', 'true_block', 'warm_up', 'outcome', 'contingency_index',
    'block_index', 'true_run_length', 'choice_valid', 'feedback_valid',
    'omission', 'source_sha256',
]
LOSS = 'per_trial_negative_log_likelihood'
PROB = 'model_probability_long'
SPLITS = ('train', 'validation', 'test')
PROB_EPS = 1e-12  # The likelihood clamp in the M5 exports.


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def window_paths(results, model, subject):
    root = results / model / subject / 'full_session_matched_v1'
    paths = {}
    for path in sorted(root.glob('window_*')):
        window = int(path.name.split('_')[1])
        if window in paths:
            raise ValueError(f'Duplicate window {window} in {root}')
        paths[window] = path
    expected = set(range(1, COUNTS[subject] + 1))
    if set(paths) != expected:
        raise ValueError(f'{root}: missing {sorted(expected - paths.keys())}, extra {sorted(paths.keys() - expected)}')
    return paths


def read_window(folder, model, subject, window, sources):
    manifest_path = folder / 'window_manifest.json'
    payload = manifest_path.read_bytes()
    manifest = json.loads(payload)
    sources[str(manifest_path.resolve())] = hashlib.sha256(payload).hexdigest()
    for field, expected in {'status': 'complete', 'model_id': model, 'mouse_id': subject,
                            'window_id': window, 'workflow': 'full_session_matched'}.items():
        if manifest.get(field) != expected:
            raise ValueError(f'{manifest_path}: unexpected {field}={manifest.get(field)!r}')
    # M5 exports carry artifact checksums and an explicit eligibility flag; the standalone
    # exports do not, so their files are hashed directly and a selected winner is required.
    strict = model in M5_MODELS

    def artifact(name):
        path = folder / name
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if strict and manifest.get('artifact_sha256', {}).get(name) != digest:
            raise ValueError(f'Artifact checksum mismatch: {path}')
        sources[str(path.resolve())] = digest
        return contents

    fit = json.loads(artifact('fit_result.json'))
    if strict:
        if fit.get('fit_eligible') is not True or fit.get('failures'):
            raise ValueError(f'Ineligible or failed fit: {folder}')
    elif ('winner' not in str(fit.get('selection_status', '')) or fit.get('winner_start_id') is None
          or fit.get('winner_start_id') != manifest.get('winner_start_id')):
        raise ValueError(f'No selected winner start: {folder} ({fit.get("selection_status")!r})')
    trials = pd.read_csv(BytesIO(artifact('trial_predictions.csv')), float_precision='round_trip',
                          usecols=lambda c: c in IDENTITY + ['model_id', 'model_evaluated', PROB, LOSS]
                          or c.startswith('fitted_'))
    trials = trials.sort_values(SORT).reset_index(drop=True)
    trials['model_evaluated'] = binary_flags(trials.model_evaluated)
    if not trials.mouse_id.eq(subject).all() or ('model_id' in trials and not trials.model_id.eq(model).all()):
        raise ValueError(f'Trial export identity mismatch: {folder}')
    if trials.duplicated(['session_id', 'source_trial_index']).any() or trials.duplicated(
            ['session_id', 'trial_index']).any():
        raise ValueError(f'Duplicate trial: {folder}')

    if set(trials.split_role) != set(SPLITS):
        raise ValueError(f'Unexpected split role: {folder}')
    expected_sessions = [manifest['training_session_ids'], manifest['validation_session_ids'],
                         [manifest['test_session_id']]]
    expected_ranks = [manifest['training_ranks'], manifest['validation_ranks'],
                      [manifest['test_rank']]]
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
    np.testing.assert_allclose(nll, -y * np.log(p) - (1 - y) * np.log1p(-p),
                               atol=1e-9, rtol=1e-8, err_msg=str(folder))

    saved = pd.read_csv(BytesIO(artifact('split_and_session_metrics.csv')), float_precision='round_trip')
    audit = []
    for split in SPLITS:
        e = evaluated.loc[evaluated.split_role.eq(split), LOSS]
        row = saved.loc[saved.session_id.eq('ALL_SESSIONS') & saved.split_role.eq(split)]
        if e.empty or len(row) != 1 or row.valid_trial_count.iloc[0] != len(e):
            raise ValueError(f'Split metrics count mismatch: {folder}/{split}')
        np.testing.assert_allclose(e.mean(), row.mean_nll.iloc[0], atol=1e-10, rtol=1e-9,
                                   err_msg=f'{folder}/{split}')
        audit.append(dict(subject=subject, window_id=window, model=model, split=split,
                          n_trials=len(e), reconstructed_mean_nll=e.mean(), matched=True))
    test_summary = saved.loc[saved.session_id.eq(manifest['test_session_id']) & saved.split_role.eq('test')]
    if len(test_summary) != 1 or test_summary.valid_trial_count.iloc[0] != audit[-1]['n_trials']:
        raise ValueError(f'Test session summary count mismatch: {folder}')
    np.testing.assert_allclose(audit[-1]['reconstructed_mean_nll'], test_summary.mean_nll.iloc[0],
                               atol=1e-10, rtol=1e-9, err_msg=f'{folder}/test session')
    return trials, manifest, audit


def collect(results):
    """Standalone NLLs on the four-model common mask; M5 contrasts on the five-model mask (check only)."""
    rows, test_trials, audits, paired_rows, paired_audits = [], [], [], [], []
    sources = {}
    models = (*STANDALONE, *M5_MODELS)
    for subject, count in COUNTS.items():
        paths = {model: window_paths(results, model, subject) for model in models}
        for window in range(1, count + 1):
            reference = None
            record = dict(subject=subject, window_id=window)
            tests, manifests = {}, {}
            for model in models:
                path = paths[model][window]
                trials, manifest, audit = read_window(path, model, subject, window, sources)
                audits.extend(audit)
                manifests[model] = manifest
                if reference is None:
                    reference = trials[IDENTITY].copy()
                else:
                    pd.testing.assert_frame_equal(reference, trials[IDENTITY], check_dtype=False,
                                                  check_exact=False, rtol=0, atol=1e-12, obj=str(path))
                tests[model] = trials.loc[trials.split_role.eq('test')].reset_index(drop=True)
                for value in audit:
                    record[f'{value["split"]}_nll__{model}'] = value['reconstructed_mean_nll']
                record[f'converged__{model}'] = manifest.get('converged', np.nan)
                record[f'termination__{model}'] = manifest.get('termination_reason', np.nan)
                record[f'selection__{model}'] = manifest.get('selected_source', np.nan) if model in M5_MODELS else \
                    json.loads((path / 'fit_result.json').read_text()).get('selection_status')
                for column in trials.filter(regex='^fitted_'):
                    values = trials[column].drop_duplicates()
                    if len(values) != 1:
                        raise ValueError(f'Fitted parameter varies across trials: {path}/{column}')
                    record[f'param__{model}__{column.removeprefix("fitted_")}'] = values.iloc[0]
            sessions = {m['test_session_id'] for m in manifests.values()}
            if len(sessions) != 1:
                raise ValueError(f'Models disagree on the test session: {subject}/{window}: {sessions}')
            full = tests[M5_FULL]
            record.update(session_id=full.session_id.iloc[0], test_rank=int(full.chronological_rank.iloc[0]))
            paired = full.loc[:, ['session_id', 'trial_index', 'source_trial_index', 'block_index']].copy()
            paired = paired.assign(subject=subject, window_id=window, test_rank=record['test_rank'])
            masks = pd.DataFrame({model: tests[model].model_evaluated for model in models})
            common = masks[list(STANDALONE)].all(axis=1)       # clustering input support
            common_m5 = masks[list(M5_MODELS)].all(axis=1)     # cross-run check only
            if not common.any() or not common_m5.any():
                raise ValueError(f'No shared evaluated trials: {subject}/{window}')
            paired['common_evaluated'] = common
            paired['common_evaluated_m5'] = common_m5
            for model in STANDALONE:
                paired[f'evaluated__{model}'] = masks[model]
                paired[f'loss__{model}'] = tests[model][LOSS].where(masks[model])
                record[f'nll__{model}'] = tests[model].loc[common, LOSS].mean()
                record[f'own_mask_nll__{model}'] = tests[model].loc[masks[model], LOSS].mean()
                paired_audits.append(dict(**{key: record[key] for key in IDS}, model=model,
                                          n_test_rows=len(full), model_evaluated=int(masks[model].sum()),
                                          common_evaluated=int(common.sum()),
                                          excluded_from_model=int((masks[model] & ~common).sum()),
                                          common_mean_nll=record[f'nll__{model}'],
                                          own_mask_mean_nll=record[f'own_mask_nll__{model}']))
            for feature, model in zip(FEATURES, STANDALONE, strict=True):
                record[feature] = record[f'nll__{model}']
            for model in M5_MODELS:
                record[f'nll__{model}'] = tests[model].loc[common_m5, LOSS].mean()
            for feature, model in zip(M5_FEATURES, M5_REDUCED, strict=True):
                record[f'm5_gain__{feature}'] = record[f'nll__{model}'] - record[f'nll__{M5_FULL}']
            record['n_common_test_trials'] = int(common.sum())
            record['n_common_test_trials_m5'] = int(common_m5.sum())
            rows.append(record)
            paired_rows.append(paired)
            # Behavior keeps the full timeline and the M5 full model's choice mask, exactly as
            # in the other clustering runs. The four-model common mask applies to the NLLs.
            test_trials.append(full[IDENTITY + ['model_evaluated', PROB, LOSS]].assign(
                subject=subject, window_id=window, common_evaluated=common))
        print(f'Audited {subject}: {count} test sessions across 4 standalone + 5 M5 models', flush=True)
    raw = pd.DataFrame(rows).sort_values(['subject', 'test_rank']).reset_index(drop=True)
    if raw.duplicated(KEYS).any() or len(raw) != sum(COUNTS.values()):
        raise ValueError('Expected 128 unique mouse/test-session pairs')
    return (raw, raw[list(FEATURES)].to_numpy(float), pd.concat(test_trials, ignore_index=True),
            pd.DataFrame(audits), pd.DataFrame(paired_audits), pd.concat(paired_rows, ignore_index=True), sources)


def raw_behavior(trials, raw_root=RAW_ROOT):
    """Join original raw rows by date and source index, verifying stimulus/context/outcome."""
    pieces, audit, sources = [], [], {}
    columns = ['session_idx', 'session_date', 'trial_isi', 'trial_type', 'block_type', 'warm_up', 'outcome',
               'lick_reaction_time', 'all_lick_reaction_times', 'all_lick_start_times_from_choice', 'Contingency_idx', 'lick_side', 'opto_tag', 'jitter_flag', 'Anti_bias']
    for subject, frame in trials.groupby('subject', sort=False):
        path = raw_root/f'{subject}_final_data.csv'
        payload = path.read_bytes()
        sources[str(path.resolve())] = hashlib.sha256(payload).hexdigest()
        source = pd.read_csv(BytesIO(payload), usecols=columns)
        del payload
        dates = frame.session_id.drop_duplicates().str.rsplit('_', n=2).str[-2].astype(int)
        source = source[source.session_date.isin(dates)].copy()
        if source[['session_idx', 'session_date']].drop_duplicates().session_date.duplicated().any():
            raise ValueError(f'Ambiguous session dates: {subject}')
        source['_index'] = source.groupby('session_idx', sort=False).cumcount()
        for sid, t in frame.groupby('session_id', sort=False):
            t = t.sort_values('source_trial_index').reset_index(drop=True)
            date = int(sid.rsplit('_', 2)[-2])
            s = source[source.session_date.eq(date)].set_index('_index')
            if len(s) != len(t) or set(s.index) != set(t.source_trial_index):
                raise ValueError(f'Raw trial population mismatch: {sid}')
            s = s.loc[t.source_trial_index].reset_index(drop=True)
            np.testing.assert_allclose(t.duration_s, s.trial_isi, atol=1e-10, rtol=0)
            for a, b in [(t.category_long, s.trial_type-1), (t.true_block, s.block_type.map({0:'N', 1:'S', 2:'L'})),
                         (t.warm_up, s.warm_up), (t.outcome, s.outcome)]:
                if not np.array_equal(a, b):
                    raise ValueError(f'Raw stimulus/context/outcome mismatch: {sid}')
            if (s.Contingency_idx.nunique() != 1 or not s.Contingency_idx.isin([1, 2]).all()
                    or not np.array_equal(s.Contingency_idx, t.contingency_index)):
                raise ValueError(f'Raw contingency mismatch or unsupported contingency: {sid}')
            t['session_idx'] = s.session_idx.to_numpy()
            t['opto_tag'] = s.opto_tag.to_numpy()
            t['jitter_flag'] = s.jitter_flag.to_numpy()
            t['Anti_bias'] = s.Anti_bias.to_numpy()
            t['negative_lick'] = s.all_lick_reaction_times.map(has_negative_array) | s.all_lick_start_times_from_choice.map(has_negative_array)
            t['latency_s'] = pd.to_numeric(s.lick_reaction_time, errors='coerce')
            t['latency_eligible'] = t.warm_up.eq(0) & ~t.negative_lick & np.isfinite(t.latency_s) & t.latency_s.ge(0)
            t['outcome_strict'] = t.outcome.replace({'RewardNaive':'Reward', 'PunishNaive':'Punish'})
            t['correct'] = t.outcome_strict.map({'Reward':1., 'Punish':0.})
            t['choice_eligible'] = t.warm_up.eq(0) & t.model_evaluated & t.choice_long.isin([0, 1])
            t['is_rare'] = t.true_block.isin(['S', 'L']) & t.category_long.ne(t.true_block.map({'S':0, 'L':1}))
            valid = t.choice_eligible & t.correct.notna()
            long_side = np.where(s.Contingency_idx.eq(2), "Left", "Right")
            raw_choice = s.lick_side.eq(long_side).astype(float).where(s.lick_side.isin(["Left", "Right"]))
            np.testing.assert_array_equal(t.loc[valid, "choice_long"], raw_choice.loc[valid])
            if not np.array_equal(t.loc[valid, 'correct'], t.loc[valid, 'choice_long'].eq(t.loc[valid, 'category_long']).astype(float)):
                raise ValueError(f'Choice/outcome mismatch: {sid}')
            audit.append(dict(subject=subject, session_id=sid, n_trials=len(t), n_rt_retained=int(t.latency_eligible.sum()),
                              n_negative_lick=int(t.negative_lick.sum()), raw_verified=True))
            pieces.append(t)
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(audit), sources
