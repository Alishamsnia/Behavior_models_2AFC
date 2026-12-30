"""Frozen-parameter coalition losses of the fitted joint M5 on each held-out test session.

For a history coalition S of {action, wsls, dynamic} the prior is
    rho_S(t) = 0.5 + sum_{k in S} w_k (rho_k(t) - 0.5),
with the fitted mixture weights w and the observed-history trajectories rho_k
saved by the fit (actual past choices and feedback; nothing is re-simulated).
The empty coalition is the frozen model with a neutral prior; the full coalition
reproduces the saved M5 predictions exactly (checked). All other parameters
(sensory noise, decision bias, lapse) stay at their fitted values.
"""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from .core import COMPONENTS, FULL
from . import data

SRC = data.REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from m5_joint_history_v1.registry import load_registry  # noqa: E402
from m5_joint_history_v1.parameters import Checkpoint, decode  # noqa: E402
from m0_sensory_v1.model.m1_bayesian import m1_bayesian_choice_probability  # noqa: E402
from m0_sensory_v1.model.bayesian import lapse_mixture  # noqa: E402

COALITIONS = tuple(frozenset(c) for r in range(4) for c in combinations(COMPONENTS, r))
HISTORY_COLUMNS = {k: f'model_{k}_history' for k in COMPONENTS}
LOG_EPS = 1e-12


def name(coalition):
    return '+'.join(k for k in COMPONENTS if k in coalition) or 'none'


def registries():
    found = {}
    for path in sorted((data.REPO/'config').glob('m5_joint_dynamic_wslsHist_action_hist_v1*.json')):
        registry = load_registry(path)
        found[registry.config_sha256] = (path, registry)
    return found


def _artifact(folder, manifest, filename, sources):
    path = folder/filename
    contents = path.read_bytes()
    digest = sha256(contents).hexdigest()
    if manifest.get('artifact_sha256', {}).get(filename) != digest:
        raise ValueError(f'Artifact checksum mismatch: {path}')
    sources[str(path.resolve())] = digest
    return contents


def _tensor(values):
    return torch.tensor(np.asarray(values, float), dtype=torch.float64)


def probability(trials, prior, parameters, registry):
    s = registry.model_settings
    with torch.no_grad():
        result = m1_bayesian_choice_probability(
            _tensor(trials.duration_s), parameters.common, registry.sensory.task_moments, _tensor(prior),
            prior_probability_epsilon=s.prior_probability_epsilon, quadratic_tolerance=s.quadratic_tolerance,
            discriminant_tolerance=s.discriminant_tolerance)
        p = lapse_mixture(result.probability_long, _tensor(trials.category_long), parameters.common)
    return p.numpy(), s.log_probability_epsilon


def in_sample_shapley(train, weights, parameters, registry):
    """Diagnostic only: the same Shapley decomposition on the window's training sessions (in-sample)."""
    scored = train[data.binary_flags(train.model_evaluated).to_numpy()]
    y = scored.choice_long.to_numpy(float)
    mean = {}
    for coalition in COALITIONS:
        prior = 0.5 + sum(weights[k]*(scored[HISTORY_COLUMNS[k]].to_numpy(float)-0.5) for k in coalition)
        p, eps = probability(scored, prior, parameters, registry)
        q = np.clip(p, eps, 1-eps)
        mean[coalition] = float(np.mean(-(y*np.log(q) + (1-y)*np.log1p(-q))))
    out = {'train_history_total': mean[frozenset()] - mean[frozenset(COMPONENTS)]}
    for k in COMPONENTS:
        others = [c for c in COMPONENTS if c != k]
        out[f'train_shapley_{k}'] = sum(
            (1/3 if r != 1 else 1/6) * (mean[frozenset(s)] - mean[frozenset((*s, k))])
            for r in range(3) for s in combinations(others, r))
    return out


def window_losses(folder, subject, window, regs, sources):
    """Per-trial coalition NLL for the test session of one window (timeline order, masked)."""
    manifest_path = folder/'window_manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    sources[str(manifest_path.resolve())] = sha256(manifest_path.read_bytes()).hexdigest()
    if manifest.get('status') != 'complete' or manifest.get('model_id') != FULL or manifest.get('window_id') != window:
        raise ValueError(f'Unexpected manifest: {manifest_path}')
    inputs = manifest['fingerprint']['inputs']
    substituted = inputs['registry_sha256'] not in regs
    if substituted:
        # The fit's config file was later edited (untracked). Use a current registry only if its model
        # settings are identical; the exact reproduction checks below then guard every other input.
        matches = [r for _, r in regs.values() if asdict(r.model_settings) == inputs['model_settings']]
        if not matches:
            raise ValueError(f'No registry matches the fitted model settings: {folder}')
        registry = matches[0]
    else:
        _, registry = regs[inputs['registry_sha256']]
    fit = json.loads(_artifact(folder, manifest, 'fit_result.json', sources))
    checkpoint = Checkpoint.from_dict(fit['best_checkpoint'])
    if checkpoint.mode != 'joint':
        raise ValueError(f'Joint checkpoint expected: {folder}')
    settings = registry.model_settings
    parameters = decode(checkpoint.raw_tensor(), lapse_max=settings.lapse_max, epsilon=settings.parameter_epsilon)
    a, b = checkpoint.weights
    weights = dict(action=a, wsls=b, dynamic=1-a-b)
    every = pd.read_csv(BytesIO(_artifact(folder, manifest, 'trial_predictions.csv', sources)), float_precision='round_trip')
    in_sample = in_sample_shapley(every[every.split_role.eq('train')], weights, parameters, registry)
    trials = every[every.split_role.eq('test')].sort_values('source_trial_index').reset_index(drop=True)
    if trials.session_id.nunique() != 1 or trials.session_id.iloc[0] != manifest['test_session_id']:
        raise ValueError(f'Test session mismatch: {folder}')
    mask = data.binary_flags(trials.model_evaluated).to_numpy()
    scored = trials[mask]
    rho = {k: scored[HISTORY_COLUMNS[k]].to_numpy(float) for k in COMPONENTS}
    y = scored.choice_long.to_numpy(float)
    out = pd.DataFrame(dict(subject=subject, window_id=window, session_id=trials.session_id,
                            source_trial_index=trials.source_trial_index, block_index=trials.block_index,
                            evaluated=mask))
    for coalition in COALITIONS:
        prior = 0.5 + sum(weights[k]*(rho[k]-0.5) for k in coalition)
        p, eps = probability(scored, prior, parameters, registry)
        if coalition == frozenset(COMPONENTS):
            np.testing.assert_allclose(prior, scored.model_prior_long, atol=1e-12, rtol=0, err_msg=str(folder))
            np.testing.assert_allclose(p, scored.model_probability_long, atol=1e-10, rtol=0, err_msg=str(folder))
        q = np.clip(p, eps, 1-eps)
        loss = np.full(len(trials), np.nan)
        loss[mask] = -(y*np.log(q) + (1-y)*np.log1p(-q))
        out[f'nll__{name(coalition)}'] = loss
    np.testing.assert_allclose(out.loc[mask, f'nll__{name(frozenset(COMPONENTS))}'],
                               scored.per_trial_negative_log_likelihood, atol=1e-9, rtol=0, err_msg=str(folder))
    test = pd.DataFrame([{**{k: np.corrcoef(rho[x], rho[y])[0, 1] if np.std(rho[x]) > 0 and np.std(rho[y]) > 0 else np.nan
                              for k, (x, y) in {'r_action_wsls': ('action', 'wsls'), 'r_action_dynamic': ('action', 'dynamic'),
                                                'r_wsls_dynamic': ('wsls', 'dynamic')}.items()}}])
    diag_path = folder/'history_allocation_diagnostics.json'
    diag = json.loads(_artifact(folder, manifest, 'history_allocation_diagnostics.json', sources)) if diag_path.exists() else {'pairs': []}
    train = {f"train_r_{p['first']}_{p['second']}": p['correlation'] for p in diag.get('pairs', [])}
    info = dict(subject=subject, window_id=window, session_id=manifest['test_session_id'], test_rank=manifest['test_rank'],
                weight_action=weights['action'], weight_wsls=weights['wsls'], weight_dynamic=weights['dynamic'],
                n_evaluated=int(mask.sum()), registry_substituted=substituted, **in_sample, **test.iloc[0].to_dict(), **train)
    return out, info


def collect(results):
    regs, sources = registries(), {}
    losses, infos = [], []
    for subject in data.COUNTS:
        paths = data.window_paths(results, FULL, subject)
        for window, folder in paths.items():
            frame, info = window_losses(folder, subject, window, regs, sources)
            losses.append(frame); infos.append(info)
        print(f'Coalition losses: {subject} ({len(paths)} windows)', flush=True)
    return pd.concat(losses, ignore_index=True), pd.DataFrame(infos), sources
