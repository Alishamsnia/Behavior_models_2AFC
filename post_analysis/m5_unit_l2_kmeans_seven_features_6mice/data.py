"""Load and audit the saved fits of the eight gain-input models for six mice.

Per-window reading and checks reuse post_analysis.m5_unit_l2_kmeans.data.read_window (manifest
status/identity, artifact checksums, split membership, NLL recomputed from saved probabilities).
Only paired held-out test losses enter the gains, on the trials evaluated by all eight models.
"""
import numpy as np
import pandas as pd

from post_analysis.m5_unit_l2_kmeans.data import IDENTITY, IDS, LOSS, PROB, RAW_ROOT, REPO, read_window, sha  # noqa: F401
from .core import FEATURES, FULL, KEYS, MODELS, REDUCED

COUNTS = {'MC06': 32, 'MC07': 30, 'MC08': 30, 'YH24LG': 36, 'MC16': 66, 'MC17': 10}
SUBJECTS = tuple(COUNTS)
# Excluded by user decision (2026-12-14): the no_short_lapse fit of these windows stopped early on
# 'FloatingPointError: M5 kappa underflowed to zero' (termination optimization_evaluation_failed), and its
# training NLL is worse than that of the nested no_lapse fit, so the fit is not a valid optimum.
EXCLUDED = {('MC17', 4): 'no_short_lapse fit stopped on kappa underflow (training NLL 1.302 > nested no_lapse 0.534)',
            ('MC17', 5): 'no_short_lapse fit stopped on kappa underflow (training NLL 0.569 > nested no_lapse 0.508)'}
SESSIONS = {m: n - sum(s == m for s, _ in EXCLUDED) for m, n in COUNTS.items()}   # clustered sessions per mouse
RESULTS = REPO / 'results_sliding_window'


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


def collect(results=RESULTS, jobs=len(COUNTS)):
    """Same as the version3 collect, for eight models x six mice (one process per mouse). Returns raw (one row
    per held-out session, sorted by subject then test rank), gains, test trials, audits and sources."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        parts = list(pool.map(_collect_subject, [results]*len(COUNTS), COUNTS))
    rows, test_trials, audits, paired_rows, paired_audits = [], [], [], [], []
    sources = {}
    for part in parts:
        for collected, new in zip((rows, test_trials, audits, paired_rows, paired_audits), part[:5]):
            collected.extend(new)
        sources.update(part[5])
    raw = pd.DataFrame(rows).sort_values(['subject', 'test_rank']).reset_index(drop=True)
    if raw.duplicated(KEYS).any() or len(raw) != sum(SESSIONS.values()):
        raise ValueError(f'Expected {sum(SESSIONS.values())} unique mouse/test-session pairs')
    return (raw, raw[list(FEATURES)].to_numpy(float), pd.concat(test_trials, ignore_index=True),
            pd.DataFrame(audits), pd.DataFrame(paired_audits), pd.concat(paired_rows, ignore_index=True), sources)


def _collect_subject(results, subject):
    count = COUNTS[subject]
    rows, test_trials, audits, paired_rows, paired_audits = [], [], [], [], []
    sources = {}
    if True:
        paths = {model: window_paths(results, model, subject) for model in MODELS}
        for window in range(1, count + 1):
            if (subject, window) in EXCLUDED:
                print(f'Excluded {subject} window {window}: {EXCLUDED[subject, window]}', flush=True)
                continue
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
                for column in trials.filter(regex='^fitted_'):
                    values = trials[column].drop_duplicates()
                    if len(values) != 1:
                        raise ValueError(f'Fitted parameter varies across trials: {path}/{column}')
                    record[f'param__{model}__{column.removeprefix("fitted_")}'] = values.iloc[0]

            full = tests[FULL]
            record.update(session_id=full.session_id.iloc[0], test_rank=int(full.chronological_rank.iloc[0]))
            masks = pd.DataFrame({model: tests[model].model_evaluated for model in MODELS})
            common = masks.all(axis=1)
            if not common.any():
                raise ValueError(f'No shared evaluated trials: {subject}/{window}')
            paired = full.loc[:, ['session_id', 'trial_index', 'source_trial_index', 'block_index']].copy()
            paired = paired.assign(subject=subject, window_id=window, test_rank=record['test_rank'],
                                   common_evaluated=common)
            for model in MODELS:
                paired[f'evaluated__{model}'] = masks[model]
                paired[f'loss__{model}'] = tests[model][LOSS].where(masks[model])
                record[f'nll__{model}'] = tests[model].loc[common, LOSS].mean()
                paired_audits.append(dict(**{key: record[key] for key in IDS}, model=model,
                                          n_test_rows=len(full), model_evaluated=int(masks[model].sum()),
                                          common_evaluated=int(common.sum()),
                                          excluded_from_model=int((masks[model] & ~common).sum()),
                                          common_mean_nll=record[f'nll__{model}']))
            for feature, model in zip(FEATURES, REDUCED, strict=True):
                delta = (tests[model][LOSS] - full[LOSS]).where(common)
                paired[feature] = delta
                record[feature] = delta.mean()
                np.testing.assert_allclose(record[feature], record[f'nll__{model}'] - record[f'nll__{FULL}'],
                                           atol=1e-12, rtol=0)
            rows.append(record)
            paired_rows.append(paired)
            test_trials.append(full[IDENTITY + ['model_evaluated', PROB, LOSS]].assign(
                subject=subject, window_id=window, common_evaluated=common))
        print(f'Audited {subject}: {SESSIONS[subject]} test sessions across all {len(MODELS)} gain-input models', flush=True)
    return rows, test_trials, audits, paired_rows, paired_audits, sources


def raw_behavior(trials, raw_root=RAW_ROOT):
    """post_analysis.m5_unit_l2_kmeans.data.raw_behavior with one change: when raw_root holds
    {subject}_session_index.csv (session_idx -> exact session id), raw sessions are matched by exact session
    id instead of by date. MC16/MC17 have several sessions on one date (short aborted runs), so the date
    alone is ambiguous. Mice without an index are matched by date exactly as in version3."""
    from io import BytesIO
    import hashlib
    from post_analysis.m5_unit_l2_kmeans.data import has_negative_array
    pieces, audit, sources = [], [], {}
    columns = ['session_idx', 'session_date', 'trial_isi', 'trial_type', 'block_type', 'warm_up', 'outcome',
               'lick_reaction_time', 'all_lick_reaction_times', 'all_lick_start_times_from_choice', 'Contingency_idx',
               'lick_side', 'opto_tag', 'jitter_flag', 'Anti_bias']
    for subject, frame in trials.groupby('subject', sort=False):
        path = raw_root/f'{subject}_final_data.csv'
        payload = path.read_bytes()
        sources[str(path.resolve())] = hashlib.sha256(payload).hexdigest()
        source = pd.read_csv(BytesIO(payload), usecols=columns)
        del payload
        index_path = raw_root/f'{subject}_session_index.csv'
        if index_path.exists():
            sources[str(index_path.resolve())] = hashlib.sha256(index_path.read_bytes()).hexdigest()
            index = pd.read_csv(index_path)
            per = source.groupby('session_idx').agg(n=('session_date', 'size'), date=('session_date', 'first'))
            index = index.set_index('session_idx')
            if (set(per.index) != set(index.index) or not per.n.eq(index.n_trials.reindex(per.index)).all()
                    or not per.date.eq(index.session_date.reindex(per.index)).all()):
                raise ValueError(f'Session index does not match the raw CSV: {index_path}')
            source['_session'] = source.session_idx.map(index.session_id)
            source = source[source._session.isin(frame.session_id.unique())].copy()
        else:
            dates = frame.session_id.drop_duplicates().str.rsplit('_', n=2).str[-2].astype(int)
            source = source[source.session_date.isin(dates)].copy()
            if source[['session_idx', 'session_date']].drop_duplicates().session_date.duplicated().any():
                raise ValueError(f'Ambiguous session dates: {subject}')
            source['_session'] = None
        source['_index'] = source.groupby('session_idx', sort=False).cumcount()
        for sid, t in frame.groupby('session_id', sort=False):
            t = t.sort_values('source_trial_index').reset_index(drop=True)
            if index_path.exists():
                s = source[source._session.eq(sid)].set_index('_index')
            else:
                s = source[source.session_date.eq(int(sid.rsplit('_', 2)[-2]))].set_index('_index')
            if len(s) != len(t) or set(s.index) != set(t.source_trial_index):
                raise ValueError(f'Raw trial population mismatch: {sid}')
            s = s.loc[t.source_trial_index].reset_index(drop=True)
            np.testing.assert_allclose(t.duration_s, s.trial_isi, atol=1e-10, rtol=0)
            for a, b in [(t.category_long, s.trial_type-1), (t.true_block, s.block_type.map({0: 'N', 1: 'S', 2: 'L'})),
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
            t['outcome_strict'] = t.outcome.replace({'RewardNaive': 'Reward', 'PunishNaive': 'Punish'})
            t['correct'] = t.outcome_strict.map({'Reward': 1., 'Punish': 0.})
            t['choice_eligible'] = t.warm_up.eq(0) & t.model_evaluated & t.choice_long.isin([0, 1])
            t['is_rare'] = t.true_block.isin(['S', 'L']) & t.category_long.ne(t.true_block.map({'S': 0, 'L': 1}))
            valid = t.choice_eligible & t.correct.notna()
            long_side = np.where(s.Contingency_idx.eq(2), 'Left', 'Right')
            raw_choice = s.lick_side.eq(long_side).astype(float).where(s.lick_side.isin(['Left', 'Right']))
            np.testing.assert_array_equal(t.loc[valid, 'choice_long'], raw_choice.loc[valid])
            if not np.array_equal(t.loc[valid, 'correct'], t.loc[valid, 'choice_long'].eq(t.loc[valid, 'category_long']).astype(float)):
                raise ValueError(f'Choice/outcome mismatch: {sid}')
            audit.append(dict(subject=subject, session_id=sid, n_trials=len(t), n_rt_retained=int(t.latency_eligible.sum()),
                              n_negative_lick=int(t.negative_lick.sum()), raw_verified=True,
                              matched_by='session id' if index_path.exists() else 'date'))
            pieces.append(t)
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(audit), sources
