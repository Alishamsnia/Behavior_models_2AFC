"""Data adapters for the Phonix complete-session cohort (new file; nothing existing is edited).

Importing this module installs, in memory and in every spawned worker that
re-imports the main script:

* the existing, unchanged adapters from ``extra_tools/run_mc16_mc17.py``
  (MC16/MC17 202606 layout + ISI-filter bypass) and, through it,
  ``extra_tools/run_yh24lg_m0.py`` (YH24LG filenames);
* one addition for MC15: files named
  ``MC15_block_single_interval_discrimination_202606_<date>_<time>`` are parsed
  and converted with the *same* ``convert_202606`` function used for MC16/MC17,
  and their continuous ISIs bypass the legacy 5+5 ISI filter.  MC15's legacy
  ``MC15_LChR2_..._V_1`` files go through the standard loader and keep the
  legacy ISI rule, exactly as the session list's selection rule states.

Optogenetics is not used anywhere in the model code (``opto_tag`` is recorded
but never read), so opto trials are ordinary trials for every mouse.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import sys

PHONIX = Path(__file__).resolve().parents[1]
REPO = PHONIX.parent
for _d in (REPO / "extra_tools", REPO / "src", REPO / "scripts", REPO / "isolated_models",
           REPO / "model_extensions", PHONIX / "tools"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import run_mc16_mc17 as _mc16_mc17  # noqa: E402  (installs MC16/MC17 + YH24LG adapters)
from m0_sensory_v1.data import preparation  # noqa: E402

MC15_202606 = re.compile(r"^(MC15)_block_single_interval_discrimination_(202606)_(\d{8}_\d{6})$")

_parse_prev = preparation.parse_behavior_file_path
_load_prev = preparation.load_session_mat
_bins_prev = preparation.has_required_isi_bins


def _parse(path):
    m = MC15_202606.fullmatch(Path(path).stem)
    if m is None:
        return _parse_prev(path)
    return preparation.SessionFileMetadata(
        mouse_id=m[1], session_id=Path(path).stem, task_version=m[2],
        session_date=datetime.strptime(m[3], "%Y%m%d_%H%M%S"))


def _load(path):
    s = _load_prev(path)
    if MC15_202606.fullmatch(Path(path).stem) and "Outcomes" in s:
        return _mc16_mc17.convert_202606(s, Path(path).stem)
    return s


def _bins(model_trials, **kw):
    passes, short, long_ = _bins_prev(model_trials, **kw)
    if len(model_trials) and model_trials["session_id"].astype(str).map(
            lambda s: MC15_202606.fullmatch(s) is not None).all():
        passes = True
    return passes, short, long_


preparation.parse_behavior_file_path = _parse
preparation.load_session_mat = _load
preparation.has_required_isi_bins = _bins

INSTALLED = True
