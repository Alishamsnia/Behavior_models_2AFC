"""M0 with kappa fixed at 1: same likelihood and optimizer as M0, kappa never moves."""

from __future__ import annotations

from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import pickle
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _directory in (ROOT / "model_extensions", ROOT / "scripts", ROOT / "src"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import m0_sensory_kappa_fixed_v1 as kf  # noqa: E402
from m0_sensory_kappa_fixed_v1 import resume  # noqa: E402
from m0_sensory_v1.model import LBFGSSettings, fit_all_initializations  # noqa: E402
from m0_sensory_v1.model import fit as m0_fit  # noqa: E402
from m0_sensory_v1.model.fit import fit_single_initialization_with_strategy  # noqa: E402
from m0_sensory_v1.model.session import SessionTrials, evaluate_mouse_objective  # noqa: E402
from m0_sensory_v1.registry import ModelRegistry, load_model_registry  # noqa: E402

torch.set_num_threads(1)
SUFFIXES = ("", "_mc06", "_mc07", "_mc16", "_mc17", "_yh24lg")
FIXED_CONFIG = ROOT / "config/m0_sensory_v1_kappa_fixed_1.json"
BASE_CONFIG = ROOT / "config/m0_sensory_v1.json"
CHANGED_FIELDS = {
    "model_id", "initializations", "initialization_table_version",
    "initialization_table_path", "initialization_table_sha256", "config_path",
}


def make_session(seed: int, role: str, n: int = 120) -> SessionTrials:
    generator = torch.Generator().manual_seed(seed)
    category = (torch.rand(n, generator=generator) < 0.5).to(torch.float64)
    duration = torch.where(
        category > 0,
        1.7 + 0.6 * torch.rand(n, generator=generator, dtype=torch.float64),
        0.2 + 0.6 * torch.rand(n, generator=generator, dtype=torch.float64),
    )
    # Bias the synthetic mouse toward "short" so M0's own kappa gradient is nonzero.
    probability_long = torch.where(category > 0, 0.7, 0.1).to(torch.float64)
    choice = (torch.rand(n, generator=generator, dtype=torch.float64) < probability_long).to(torch.float64)
    return SessionTrials(
        mouse_id="SYN", session_id=f"s{seed}", duration_s=duration,
        category_long=category, choice_long=choice, split_role=role,
    )


@pytest.fixture(scope="module")
def registries():
    return load_model_registry(BASE_CONFIG), kf.load_m0_kappa_fixed_registry(FIXED_CONFIG)


@pytest.fixture(scope="module")
def data():
    train = (make_session(1, "train"), make_session(2, "train"))
    validation = (make_session(3, "validation"),)
    return train, validation


# ---------------------------------------------------------------- registry


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_registry_inherits_every_m0_setting_except_identity_and_kappa(suffix):
    fixed = kf.load_m0_kappa_fixed_registry(ROOT / f"config/m0_sensory_v1_kappa_fixed_1{suffix}.json")
    base = load_model_registry(ROOT / f"config/m0_sensory_v1{suffix}.json")
    assert isinstance(fixed, kf.FixedKappaRegistry)
    assert fixed.model_id == "M0_sensory_v1_kappa_fixed_1"
    assert fixed.base_registry_path == base.config_path
    for field in fields(ModelRegistry):
        if field.name not in CHANGED_FIELDS:
            assert getattr(fixed, field.name) == getattr(base, field.name), field.name
    assert len(fixed.initializations) == len(base.initializations) == 8
    for new, old in zip(fixed.initializations, base.initializations, strict=True):
        assert new.start_id == old.start_id
        assert (new.w, new.s0, new.ell_short, new.ell_long) == (old.w, old.s0, old.ell_short, old.ell_long)
        assert new.kappa == 1.0
        assert new.raw_tensor(lapse_max=fixed.lapse_max, epsilon=fixed.parameter_epsilon)[4].item() == 0.0


def test_registry_pickles_with_its_class(registries):
    _, fixed = registries
    clone = pickle.loads(pickle.dumps(fixed))
    assert type(clone) is kf.FixedKappaRegistry and clone == fixed


def _write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _overlay(tmp_path: Path, *, table: dict | None = None, **changes) -> Path:
    config = json.loads(FIXED_CONFIG.read_text())
    config["base_registry"]["file"] = str(BASE_CONFIG)
    table_path = ROOT / config["initialization_table"]["file"]
    original_table = json.loads(table_path.read_text())
    original_table["derived_from"]["file"] = str(ROOT / original_table["derived_from"]["file"])
    table = original_table if table is None else table(original_table)
    new_table = _write(tmp_path / "config/initializations/table.json", table)
    config["initialization_table"]["file"] = str(new_table)
    config["initialization_table"]["sha256"] = hashlib.sha256(new_table.read_bytes()).hexdigest()
    config.update(changes)
    return _write(tmp_path / "config/overlay.json", config)


def test_valid_relocated_overlay_loads(tmp_path):
    assert kf.load_m0_kappa_fixed_registry(_overlay(tmp_path)).model_id == kf.MODEL_ID


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"fixed_kappa": 2.0}, "exactly 1"),
        ({"fixed_kappa": True}, "exactly 1"),
        ({"kappa_mode": "free"}, "fixed_one"),
        ({"model_id": "M0_sensory_v1"}, "identity"),
        ({"extra": 1}, "keys"),
        ({"base_registry": {"file": str(BASE_CONFIG), "sha256": "0" * 64}}, "checksum"),
    ],
)
def test_bad_overlay_is_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        kf.load_m0_kappa_fixed_registry(_overlay(tmp_path, **changes))


def _edit_start(field, value):
    def edit(table):
        table["starts"][2][field] = value
        return table
    return edit


@pytest.mark.parametrize(
    "edit, message",
    [
        (_edit_start("kappa", 0.5), "kappa must be exactly 1"),
        (_edit_start("w", 0.011), "w differs"),
        (_edit_start("s0", 0.7), "s0 differs"),
    ],
)
def test_start_table_must_be_m0_starts_with_kappa_one(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        kf.load_m0_kappa_fixed_registry(_overlay(tmp_path, table=edit))


def test_plain_registry_cannot_carry_fixed_identity(registries):
    base, _ = registries
    with pytest.raises(ValueError):
        kf.FixedKappaRegistry(**{f.name: getattr(base, f.name) for f in fields(ModelRegistry)})


# ---------------------------------------------------------------- objective


def _start_raw(registry, start_index=1):
    start = registry.initializations[start_index]
    return start.raw_tensor(lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon)


def test_hook_is_installed_once():
    hook = m0_fit._objective
    kf.install_objective_hook()
    assert m0_fit._objective is hook and kf.objective_hook_installed()


def test_fixed_likelihood_equals_m0_at_kappa_one_and_kappa_gradient_is_zero(registries, data):
    base, fixed = registries
    train, _ = data
    raw_fixed = _start_raw(fixed).requires_grad_(True)
    raw_base = _start_raw(fixed).requires_grad_(True)
    loss_fixed = m0_fit._objective(train, raw_fixed, fixed, role="train").loss
    loss_base = m0_fit._objective(train, raw_base, base, role="train").loss
    assert loss_fixed.item() == loss_base.item()
    loss_fixed.backward()
    loss_base.backward()
    assert raw_fixed.grad[4].item() == 0.0
    assert abs(raw_base.grad[4].item()) > 1e-6  # M0 would move kappa here
    torch.testing.assert_close(raw_fixed.grad[:4], raw_base.grad[:4], rtol=0, atol=0)


def test_hook_does_not_change_m0(registries, data):
    base, _ = registries
    train, _ = data
    raw = _start_raw(base, 2)
    hooked = m0_fit._objective(train, raw, base, role="train").loss
    direct = evaluate_mouse_objective(
        train, raw, base.task_moments, objective_weighting=base.objective_weighting,
        required_split_role="train", lapse_max=base.lapse_max,
        parameter_epsilon=base.parameter_epsilon,
        log_probability_epsilon=base.log_probability_epsilon,
    ).loss
    assert hooked.item() == direct.item()


def test_nonzero_log_kappa_is_refused(registries, data):
    _, fixed = registries
    train, _ = data
    raw = _start_raw(fixed).clone()
    raw[4] = 1e-12
    with pytest.raises(ValueError, match="log\\(kappa\\) != 0"):
        m0_fit._objective(train, raw, fixed, role="train")


def test_fixed_model_id_without_fixed_registry_is_refused(registries, data):
    base, _ = registries
    train, _ = data
    disguised = replace(base, model_id=kf.MODEL_ID)
    with pytest.raises(TypeError):
        m0_fit._objective(train, _start_raw(base), disguised, role="train")


# ---------------------------------------------------------------- optimizer


SHORT_LBFGS = LBFGSSettings(maximum_steps=30)


@pytest.mark.parametrize("strategy", ["lbfgs", "adam", "hybrid"])
def test_every_m0_optimizer_keeps_kappa_exactly_one(registries, data, strategy):
    base, fixed = registries
    train, validation = data
    options = dict(optimizer_strategy=strategy, lbfgs_settings=SHORT_LBFGS)
    if strategy == "adam":
        options = dict(optimizer_strategy="adam", max_epochs_override=40)
    elif strategy == "hybrid":
        options["adam_warmup_epochs"] = 10
    result = fit_single_initialization_with_strategy(
        train, validation, fixed, fixed.initializations[1], **options
    )
    assert result.exception_message is None
    assert result.model_id == kf.MODEL_ID
    assert result.initial_raw_parameters[4] == 0.0 and result.best_raw_parameters[4] == 0.0
    assert result.best_constrained_parameters[4] == 1.0
    assert result.best_fresh_training_mean_nll < result.initial_training_mean_nll
    # Same start under M0 moves kappa: the restriction is real, not a no-op.
    free = fit_single_initialization_with_strategy(
        train, validation, base, base.initializations[1], **options
    )
    assert free.best_constrained_parameters[4] != base.initializations[1].kappa


def test_parallel_multistart_workers_keep_kappa_fixed(registries, data, tmp_path):
    """Spawned workers here do not import the runner script; the registry class does it."""

    _, fixed = registries
    train, validation = data
    summary = fit_all_initializations(
        train, validation, fixed, output_directory=tmp_path,
        optimizer_strategy="lbfgs", lbfgs_settings=SHORT_LBFGS,
        parallel_workers=2, cpu_threads_per_worker=1,
    )
    assert summary.model_id == kf.MODEL_ID and len(summary.runs) == 8
    for run in summary.runs:
        assert run.exception_message is None
        assert run.best_raw_parameters[4] == 0.0 and run.best_constrained_parameters[4] == 1.0
    saved = json.loads((tmp_path / "start_01.json").read_text())
    assert saved["best_constrained_parameters"][4] == 1.0
    snapshot = saved["model_registry_snapshot"]
    assert snapshot["model_id"] == kf.MODEL_ID and snapshot["kappa_mode"] == "fixed_one"
    assert snapshot["resolved_artifacts"]["initialization_table_sha256"] == fixed.initialization_table_sha256


# ---------------------------------------------------------------- resume


def test_resume_fingerprint(registries):
    _, fixed = registries
    written = resume.manifest_fingerprint_for_write(False, None, fixed, ROOT / "src")
    assert set(written) == {"source_code_sha256", "kappa_fixed_extension_sha256"}
    assert not resume.manifest_fingerprint_is_stale({"resume_fingerprint": written}, fixed, ROOT / "src")
    changed = dict(written, kappa_fixed_extension_sha256="0" * 64)
    assert resume.manifest_fingerprint_is_stale({"resume_fingerprint": changed}, fixed, ROOT / "src")
    assert resume.manifest_fingerprint_is_stale({"status": "complete"}, fixed, ROOT / "src")
    assert not resume.manifest_fingerprint_is_stale({}, fixed, ROOT / "src")
    previous = {"resume_fingerprint": {"old": "value"}}
    assert resume.manifest_fingerprint_for_write(True, previous, fixed, ROOT / "src") == {"old": "value"}


# ---------------------------------------------------------------- runner script


def _runner_script():
    import run_m0_sensory_kappa_fixed_1_sliding_window as script
    return script


def test_runner_installs_everything_in_this_process():
    state = _runner_script().process_state()
    assert all(state.values()), state


def test_option_parsing():
    option = _runner_script()._option
    assert option(["--workflow", "full_session_matched"], "--workflow") == "full_session_matched"
    assert option(["--workflow=full_session_matched"], "--workflow") == "full_session_matched"
    assert option(["--other", "x"], "--workflow", "d") == "d"
    with pytest.raises(SystemExit):
        option(["--workflow"], "--workflow")


def _fake_outputs(root: Path, kappa_raw: float, fingerprint: dict | None):
    run = {
        "model_id": kf.MODEL_ID, "start_id": 1,
        "initial_raw_parameters": [0.1, 0.2, -3.0, -3.0, 0.0],
        "best_raw_parameters": [0.1, 0.2, -3.0, -3.0, kappa_raw],
        "initial_constrained_parameters": [0.1, 0.2, 0.05, 0.05, 1.0],
        "best_constrained_parameters": [0.1, 0.2, 0.05, 0.05, float(torch.exp(torch.tensor(kappa_raw)))],
    }
    window = root / "sliding" / kf.MODEL_ID / "SYN/full_session_matched_v1/window_001_x"
    _write(window / "fit_result.json", {"runs": [dict(run, start_id=i) for i in range(1, 9)]})
    _write(window / "window_manifest.json", {"status": "complete", "resume_fingerprint": fingerprint})


def test_verify_accepts_fixed_and_rejects_moved_kappa_or_missing_fingerprint(tmp_path):
    script = _runner_script()
    good = {"source_code_sha256": "a", "kappa_fixed_extension_sha256": "b"}
    _fake_outputs(tmp_path / "ok", 0.0, good)
    assert script.verify(tmp_path / "ok/sliding", tmp_path / "ok/single") == 0
    _fake_outputs(tmp_path / "moved", 1e-9, good)
    with pytest.raises(RuntimeError, match="log\\(kappa\\)"):
        script.verify(tmp_path / "moved/sliding", tmp_path / "moved/single")
    _fake_outputs(tmp_path / "nofp", 0.0, {"source_code_sha256": "a"})
    with pytest.raises(RuntimeError, match="fingerprint"):
        script.verify(tmp_path / "nofp/sliding", tmp_path / "nofp/single")
