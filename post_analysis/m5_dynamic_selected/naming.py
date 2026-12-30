"""Presentation names only; internal selection IDs and numerical labels stay stable."""
FOLDERS = {
    'A1': 'test_dynamic_gain_above_zero',
    'A2': 'test_dynamic_gain_above_0p001_nats_per_trial',
    'A3': 'test_dynamic_gain_above_0p002_nats_per_trial',
    'A4': 'test_dynamic_gain_above_0p005_nats_per_trial',
    'R1': 'test_dynamic_to_sensory_ratio_at_least_1_percent',
    'R2': 'test_dynamic_to_sensory_ratio_at_least_2_percent',
    'R3': 'test_dynamic_to_sensory_ratio_at_least_5_percent',
    'T': 'exploratory_test_dynamic_gain_above_0p005_nats_per_trial',
}
TITLES = {
    'A1': 'Held-out test dynamic gain > 0',
    'A2': 'Held-out test dynamic gain > 0.001 nats/trial',
    'A3': 'Held-out test dynamic gain > 0.002 nats/trial',
    'A4': 'Held-out test dynamic gain > 0.005 nats/trial',
    'R1': 'Held-out test dynamic/sensory ratio >= 1%',
    'R2': 'Held-out test dynamic/sensory ratio >= 2%',
    'R3': 'Held-out test dynamic/sensory ratio >= 5%',
    'T': 'Exploratory: test dynamic gain > 0.005 nats/trial',
}
TICKS = {'A1': 'Gain > 0', 'A2': 'Gain > 0.001', 'A3': 'Gain > 0.002', 'A4': 'Gain > 0.005',
         'R1': 'Ratio >= 1%', 'R2': 'Ratio >= 2%', 'R3': 'Ratio >= 5%', 'T': 'Test gain > 0.005*'}
GROUP_NAMES = {1: 'Selected', 2: 'Active, unselected', 3: 'Inactive'}
GROUP_FOLDERS = {1: 'selected_dynamic_context', 2: 'active_dynamic_context_not_selected', 3: 'inactive_dynamic_context'}
GROUP_DEFINITIONS = {
    1: 'Selected: active dynamic component and selection rule satisfied',
    2: 'Active, unselected: dynamic weight > 0.001; selection rule not satisfied',
    3: 'Inactive: dynamic weight <= 0.001',
}


def variant_path(root, vid):
    """Canonical output path, with read compatibility for earlier publications."""
    canonical = root / FOLDERS[vid]
    return canonical if canonical.exists() else root / vid


def group_codes(series):
    """Read stable numeric codes and group names from either publication format."""
    aliases = {'D': 1, 'A0': 2, 'I': 3, **{v: k for k, v in GROUP_NAMES.items()}}
    return series.map(lambda value: aliases.get(str(value), value)).astype(int)
