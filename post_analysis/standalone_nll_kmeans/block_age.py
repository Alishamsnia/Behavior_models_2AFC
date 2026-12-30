"""The all-cluster block-age supplement for one standalone-NLL share K-means partition (K=3, 4 or 5)."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from post_analysis.cluster3_block_age.analysis import prepare, fit_logistic
from post_analysis.cluster_block_age_k5 import analysis as reference

PHASES = reference.PHASES
LAST = reference.LAST
SCAN_W = reference.SCAN_W
CONDITIONS = ('common', 'rare')
MIN_COMPLETE_LENGTH = reference.MID[1] + LAST


def phase_windows(full):
    """Assign the reference phases only where last-five and trials 9–15 do not overlap."""
    frame = full.assign(from_end=full.observed_block_length - full.block_age + 1)
    frame['phase'] = np.select(
        [frame.block_age.between(*reference.EARLY), frame.block_age.between(*reference.MID),
         frame.from_end.le(LAST)], list(PHASES), default='outside')
    frame['eligible'] = (frame.choice_eligible & frame.correct.notna() & frame.warm_up.eq(0)
                         & frame.true_block.isin(['S', 'L']) & frame.complete_block
                         & frame.observed_block_length.ge(MIN_COMPLETE_LENGTH)
                         & frame.phase.ne('outside'))
    return frame


def window_scan(full, repetitions, rng):
    """Reference matched-cell/session bootstrap with explicit unsupported cells."""
    usable = full.loc[full.choice_eligible & full.correct.notna() & full.warm_up.eq(0)
                      & full.true_block.isin(['S', 'L']) & full.complete_block]
    rows = []
    for context, directions in reference.DIRECTIONS.items():
        for width in SCAN_W:
            trials = usable.loc[usable.true_block.isin(directions)
                                & usable.observed_block_length.ge(reference.MID[1] + width)].copy()
            trials['phase'] = np.select(
                [trials.block_age.between(*reference.MID), trials.from_end.le(width)],
                ['ref', 'late'], default='outside')
            trials = trials[trials.phase.ne('outside')]
            weights = reference.balance_weights(trials, ['ref', 'late'])
            cells = trials.assign(w=weights, wy=weights * trials.against_block)
            cells = cells[cells.w.gt(0)].groupby(['session_id', 'is_rare', 'phase'])[['w', 'wy']].sum()
            means = (cells.wy / cells.w).unstack('phase').reindex(columns=['ref', 'late'])
            delta = (means.late - means.ref).unstack('is_rare').reindex(columns=[False, True]).dropna()
            values = delta.assign(index=delta.mean(axis=1)).to_numpy()
            if len(values):
                estimate = values.mean(axis=0)
                draws = np.array([values[rng.integers(len(values), size=len(values))].mean(axis=0)
                                  for _ in range(repetitions)])
                lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
                if len(values) == 1:  # resampling one session gives a false zero-width interval
                    lo = hi = np.full(3, np.nan)
            else:
                estimate = lo = hi = np.full(3, np.nan)
            for name, mean, lower, upper in zip((*CONDITIONS, 'index'), estimate, lo, hi, strict=True):
                rows.append(dict(context=context, W=width, measure=name, mean=mean,
                                 lo=lower, hi=upper, n_sessions=len(values)))
    return pd.DataFrame(rows)


def adjusted(trials, mode, repetitions, cluster):
    phases = PHASES if mode == 'three_phase' else PHASES[1:]
    scoped = trials[trials.phase.isin(phases)].reset_index(drop=True)
    fields = ['contrast', 'contrast_mid', *PHASES]
    bounds = {f'{field}_{side}': np.nan for field in fields for side in ('lo', 'hi')}
    weights = reference.balance_weights(scoped, phases)
    def unsupported(status, detail=''):
        point = pd.DataFrame([dict(context=context, condition=condition, n_sessions=0)
                              for context in reference.DIRECTIONS for condition in CONDITIONS])
        point = point.assign(**dict.fromkeys(fields, np.nan))
        return point.assign(**bounds, n_trials=len(scoped), n_blocks=scoped.block_uid.nunique(),
                            n_sessions_total=scoped.session_id.nunique(), bootstrap_reps=0,
                            redraws=0, fit_converged=False, status=status, diagnostic=detail)

    if weights.sum() == 0:
        return unsupported('no_matched_support')
    design = reference.build_design(scoped, mode)
    try:
        fit = fit_logistic(design)
    except ValueError as exc:
        if not str(exc).startswith('Unidentified unpenalized'):
            raise
        return unsupported('unidentified_fit', str(exc))
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        return unsupported('point_fit_failed', str(exc))
    point = reference.standardize(design, fit)
    if mode == 'binary':
        point[['contrast', PHASES[0]]] = np.nan
    metadata = dict(n_trials=len(scoped), n_blocks=scoped.block_uid.nunique(),
                    n_sessions_total=trials.session_id.nunique(), fit_converged=fit.converged,
                    fit_rank=fit.rank, fit_condition=fit.condition)
    try:
        draws, redraws = reference.robust_bootstrap(design, fit, repetitions, reference.SEED + cluster)
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        return point.assign(**bounds, **metadata, bootstrap_reps=0, redraws=np.nan,
                            status='bootstrap_failed', diagnostic=str(exc))
    if mode == 'binary':
        draws[['contrast', PHASES[0]]] = np.nan
    ci = draws.groupby(['context', 'condition'])[fields].quantile([.025, .975]).unstack()
    ci.columns = [f'{c}_{"lo" if q == .025 else "hi"}' for c, q in ci.columns]
    return point.merge(ci.reset_index(), on=['context', 'condition'], validate='one_to_one').assign(
        **metadata, bootstrap_reps=repetitions, redraws=redraws, status='estimated', diagnostic='')


def run(trials, labels, root, repetitions, scan_repetitions, k):
    out = root / f'10_all_clusters_block_age_and_sequences_K{k}'
    tables = out / 'tables'
    tables.mkdir(parents=True)
    data = trials.merge(labels[['subject', 'session_id', 'cluster_label']],
                        on=['subject', 'session_id'], validate='many_to_one')
    result = {}
    short_audits = []
    for cluster in range(1, k+1):
        print(f'All-cluster block-age supplement: K{k} C{cluster}', flush=True)
        tagged = data[data.cluster_label.eq(cluster)]
        full = prepare(tagged)
        blocks = full.loc[full.true_block.isin(['S', 'L']) & full.complete_block,
                          ['subject', 'session_id', 'block_uid', 'observed_block_length']].drop_duplicates()
        blocks['eligible_for_phase_comparison'] = blocks.observed_block_length.ge(MIN_COMPLETE_LENGTH)
        blocks['maximum_nonoverlapping_scan_width'] = (
            blocks.observed_block_length - reference.MID[1]).clip(lower=0, upper=max(SCAN_W))
        short_audits.append(blocks.assign(cluster=cluster))
        comparison = phase_windows(full)
        eligible = comparison.loc[comparison.eligible].reset_index(drop=True)
        audits = []
        for (mouse, session), g in tagged.groupby(['subject', 'session_id']):
            audits.append(dict(subject=mouse, session_id=session, n_raw=len(g),
                               n_valid=int(g.choice_eligible.sum()),
                               contingency=int(g.contingency_index.iloc[0]),
                               opto_trials=int(g.opto_tag.ne(0).sum()),
                               jitter_trials=int(g.jitter_flag.ne(0).sum()),
                               anti_bias_trials=int(g.Anti_bias.ne(0).sum())))
        frames = {
            'audit': pd.DataFrame(audits),
            'observed': reference.observed(eligible),
            'binary': adjusted(eligible, 'binary', repetitions, cluster),
            'three_phase': adjusted(eligible, 'three_phase', repetitions, cluster),
            'scan': window_scan(comparison, scan_repetitions, np.random.default_rng(reference.SEED)),
            'performance': reference.performance(full),
            'support': eligible.groupby(['true_block', 'is_rare', 'phase']).size().rename('n_trials').reset_index(),
        }
        for name, frame in frames.items():
            result.setdefault(name, []).append(frame.assign(cluster=cluster))
    for name, frames in result.items():
        pd.concat(frames, ignore_index=True).to_csv(tables / f'block_age_{name}.csv', index=False)
    pd.concat(short_audits, ignore_index=True).to_csv(tables / 'block_age_formal_block_support.csv', index=False)
    # The legacy report has its own rcParams; isolate those from the other pages.
    with plt.rc_context():
        from .block_age_report import make_report
        make_report(out, root, repetitions, scan_repetitions, k)
