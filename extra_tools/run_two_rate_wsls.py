#!/usr/bin/env python3
"""Validate or run the new two-rate WSLS sliding experiment for one subject."""
import argparse
import json
import sys

import two_rate_wsls_adapter as adapter
import run_extended_wsls_two_rates_sliding_window as runner


def check_subject(mouse):
    from m0_sliding_window_v1 import build_sliding_windows
    registry = runner.load_extended_wsls_two_rates_model_registry(
        adapter.registry_path(mouse, "extended_wsls_two_rates_v1"))
    prepared = runner.prepare_sliding_data(adapter.raw_root(mouse), registry)
    frame = prepared.canonical_trials
    feedback = frame["feedback_valid"].astype(bool)
    valid = frame["choice_long"].isin([0, 1]) & frame["category_long"].isin([0, 1])
    if (feedback & ~valid).any():
        raise ValueError(f"{mouse}: feedback-valid trials with undefined win/loss outcome")
    return {"mouse_id": mouse, "model_id": registry.model_id,
            "sessions": len(prepared.assignments),
            "windows": len(build_sliding_windows(prepared.assignments)),
            "starts_per_window": len(registry.initializations),
            "feedback_valid_trials": int(feedback.sum()),
            "feedback_valid_unknown_outcomes": int((feedback & ~valid).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mouse", choices=adapter.MICE)
    parser.add_argument("--check-only", action="store_true")
    args, extra = parser.parse_known_args()
    if args.check_only:
        if extra:
            parser.error("--check-only accepts no runner options")
        print(json.dumps(check_subject(args.mouse), indent=2), flush=True)
        return 0
    sys.argv = [runner.__name__, "--raw-data-root", str(adapter.raw_root(args.mouse)),
                "--registry", str(adapter.registry_path(args.mouse, "extended_wsls_two_rates_v1")),
                "--workflow", "full_session_matched", *extra]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
