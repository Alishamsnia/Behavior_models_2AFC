"""Scientific invariants: causal histories, real trial clocks, and validation."""
import numpy as np
import pandas as pd
from scipy.special import expit

from post_analysis.cluster3_block_age.analysis import (
    Spec, prepare, build_design, fit_logistic, reference_weights,
    bootstrap_weights, cv_splits,
    standardize, Design, Fit, age_columns, cv_gain_intervals, run,
)


def timeline(n=90):
    category = np.tile([0, 0, 1, 0, 1, 1], 15)[:n]
    choice = category.copy().astype(float)
    choice[::7] = 1 - choice[::7]
    correct = (choice == category).astype(float)
    return pd.DataFrame(dict(session_id="s", subject="MC06", source_trial_index=np.arange(n), true_block=np.repeat(["N", "S", "L"], 30)[:n], category_long=category, duration_s=np.where(category == 0, .8, 1.7), choice_long=choice, correct=correct, outcome=np.where(correct == 1, "Reward", "Punish"), model_evaluated=True, choice_eligible=True, warm_up=0))


def test_omission_keeps_clock_and_does_not_bridge_history():
    d = timeline()
    d.loc[42, ["choice_long", "correct"]] = np.nan
    d.loc[42, "outcome"] = "DidNotChoose"
    d.loc[42, ["model_evaluated", "choice_eligible"]] = False
    g = prepare(d)
    assert g.loc[43, "block_age"] == 14
    assert g.loc[43, "action_lag1"] == 0
    assert g.loc[43, "missing_lag1"] == 1
    assert g.loc[44, "missing_lag2"] == 1


def test_future_choices_cannot_change_earlier_histories():
    d = timeline(); original = prepare(d)
    d.loc[55:, "choice_long"] = 1 - d.loc[55:, "choice_long"]
    d.loc[55:, "correct"] = 1 - d.loc[55:, "correct"]
    d.loc[55:, "outcome"] = np.where(d.loc[55:, "correct"].eq(1), "Reward", "Punish")
    changed = prepare(d)
    cols = [c for c in original if "_lag" in c or "_tail_" in c]
    pd.testing.assert_frame_equal(original.loc[:55, cols], changed.loc[:55, cols])


def test_histories_use_current_block_orientation_and_survive_boundaries():
    g = prepare(timeline())
    expected = -(2 * g.loc[59, "choice_long"] - 1)
    assert g.loc[60, "action_lag1"] == expected
    assert g.loc[60, "block_age"] == 1
    assert g.loc[60, "action_tail_slow"] != 0


def test_invalid_timeline_is_rejected():
    import pytest
    with pytest.raises(ValueError, match="Timeline gaps"):
        prepare(timeline().drop(index=40))


def support_frame():
    records = []
    for mouse, n_sessions in [("MC06", 2), ("MC07", 3)]:
        for s in range(n_sessions):
            for b in range(8):
                for age in range(8, 29):
                    records.append(dict(subject=mouse, session_id=f"{mouse}_{s}", block_number=b, block_uid=f"{mouse}_{s}_{b}", block_age=age, phase="8-14" if age <= 14 else "15-21" if age <= 21 else "22-28", duration_key=.8 if age % 2 else 1.7, true_block="S" if b % 2 else "L"))
    return pd.DataFrame(records)


def test_overlap_reference_balances_phase_mass():
    d = support_frame(); w, cells = reference_weights(d)
    assert cells.supported.all()
    d["w"] = w; d["late"] = d.block_age >= 22
    sums = d.groupby(["session_id", "duration_key", "true_block", "late"]).w.sum().unstack()
    np.testing.assert_allclose(sums[False], sums[True])


def test_forward_folds_have_no_future_training_or_block_overlap():
    d = support_frame(); all_test = []
    for _, train, test in cv_splits(d):
        assert not set(d.loc[train, "block_uid"]) & set(d.loc[test, "block_uid"])
        for session in d.session_id.unique():
            own = d.session_id.eq(session)
            assert d.loc[train & own, "block_number"].max() < d.loc[test & own, "block_number"].min()
        all_test.extend(np.flatnonzero(test))
    assert len(all_test) == len(set(all_test))


def test_bootstrap_preserves_entire_original_block_units():
    d = support_frame()
    w = bootstrap_weights(d, np.random.default_rng(1), span=3)
    assert (w >= 0).all()
    assert pd.Series(w).groupby(d.block_uid).nunique().eq(1).all()
    for _, g in d.assign(w=w).groupby("session_id"):
        assert g.groupby("block_uid").w.first().sum() == g.block_uid.nunique()


def test_logistic_fit_recovers_known_exogenous_age_signal():
    # Numerical recovery only; this is not a behavioral power simulation.
    from post_analysis.cluster3_block_age.analysis import Design
    rng = np.random.default_rng(4); n = 8000
    x = rng.normal(size=n); late = rng.binomial(1, .3, n)
    y = rng.binomial(1, expit(-.5 + .6 * x + .8 * late))
    design = Design(np.column_stack([np.ones(n), x, late]), ["intercept", "x", "age"], np.array([0., .5, .5]), np.array([False, True, False]), [2], pd.DataFrame({"against_block": y}), Spec())
    fit = fit_logistic(design)
    assert fit.converged
    np.testing.assert_allclose(fit.beta, [-.5, .6, .8], atol=.12)
    without = fit_logistic(design, include_age=False)
    assert without.beta[2] == 0


def test_iid_bootstrap_retains_both_directions_in_every_session():
    d = support_frame(); rng = np.random.default_rng(2)
    for _ in range(60):
        weights = bootstrap_weights(d, rng, span=1)
        counts = d[weights > 0].groupby("session_id").true_block.nunique()
        assert counts.eq(2).all()
        original = d.drop_duplicates("block_uid").groupby(["session_id", "true_block"]).size()
        resampled = d.assign(w=weights).groupby(["session_id", "true_block", "block_uid"]).w.first().groupby(["session_id", "true_block"]).sum()
        np.testing.assert_array_equal(resampled.reindex(original.index), original)


def test_standardization_equal_sessions_then_mice_with_unsupported_cells():
    rows = []
    for mouse, sessions in [("MC06", ["a"]), ("MC07", ["b", "c"])]:
        for sid in sessions:
            for rare in [False, True]:
                for age, n in [(10, 2 if sid == "a" else 11), (25, 9 if sid == "c" else 3)]:
                    rows.extend(dict(subject=mouse, session_id=sid, is_rare=rare, block_age=age, phase="8-14" if age == 10 else "22-28", duration_key=1.7 if rare else .8, true_block="S", high_baseline=float(sid == "c")) for _ in range(n))
    # An unmatched sensory cell must contribute zero reference mass.
    rows.extend(dict(subject="MC06", session_id="a", is_rare=False, block_age=10, phase="8-14", duration_key=.5, true_block="S", high_baseline=0.) for _ in range(50))
    d = pd.DataFrame(rows); spec = Spec(); age, names = age_columns(d, spec)
    X = np.column_stack([np.ones(len(d)), d.high_baseline, age])
    design = Design(X, ["intercept", "high", *names], np.zeros(X.shape[1]), np.zeros(X.shape[1], bool), list(range(2, X.shape[1])), d, spec)
    beta = np.array([-np.log(3), np.log(9), np.log(3), 0., np.log(3), 0.])
    fit = Fit(beta, True, 1, 0., len(beta), 1., len(beta))
    estimate, session = standardize(design, fit)
    common = estimate[estimate.condition.eq("common")].set_index("subject").contrast
    # a: .25->.5; b: .25->.5; c: .75->.9.
    np.testing.assert_allclose(common.loc[["MC06", "MC07", "Equal mouse"]], [.25, .20, .225])
    assert session.session_id.nunique() == 3
    ref, _ = reference_weights(d)
    assert (ref[d.duration_key.eq(.5)] == 0).all()
    rare = estimate[estimate.condition.eq("rare")].contrast
    np.testing.assert_allclose(rare, 0, atol=1e-12)


def test_three_validation_blocks_have_nonzero_resampling_variability():
    d = pd.DataFrame([dict(scheme="forward", subject=mouse, session_id=mouse, block_number=b, gain_nats_per_trial=float(b - 1)) for mouse in ["MC06", "MC07"] for b in range(3)])
    _, intervals = cv_gain_intervals(d, repetitions=100)
    assert (intervals.gain_ci_high > intervals.gain_ci_low).all()


def test_failed_rerun_invalidates_old_completion(tmp_path, monkeypatch):
    import pytest
    import post_analysis.cluster3_block_age.analysis as module
    (tmp_path / "completion.json").write_text('{"complete":true}')
    def fail():
        raise ValueError("input mismatch")
    monkeypatch.setattr(module, "load_inputs", fail)
    with pytest.raises(ValueError, match="input mismatch"):
        run(tmp_path, repetitions=1, sensitivity_repetitions=1)
    assert not (tmp_path / "completion.json").exists()


def test_unidentified_unpenalized_offsets_are_rejected():
    import pytest
    X = np.column_stack([np.ones(10), np.tile([0., 1.], 5), np.tile([0., 1.], 5)])
    design = Design(X, ["intercept", "session", "side"], np.zeros(3), np.zeros(3, bool), [], pd.DataFrame({"against_block": np.tile([0., 1.], 5)}), Spec())
    with pytest.raises(ValueError, match="Unidentified"):
        fit_logistic(design)
    # A full-rank session/side design becomes unidentified only after one
    # direction of a non-reference session receives zero sample weight.
    X = np.column_stack([np.ones(12), [0.] * 4 + [1.] * 8, [0.] * 4 + [1.] * 4 + [-1.] * 4])
    design = Design(X, ["intercept", "session", "side"], np.zeros(3), np.zeros(3, bool), [], pd.DataFrame({"against_block": np.tile([0., 1.], 6)}), Spec())
    assert fit_logistic(design).converged
    with pytest.raises(ValueError, match="Unidentified"):
        fit_logistic(design, weights=np.r_[np.ones(8), np.zeros(4)])
