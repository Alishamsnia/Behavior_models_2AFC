"""Presentation adapters must preserve numerical selection codes and stable paths."""
import json
from pathlib import Path

import pandas as pd

from post_analysis.m5_dynamic_selected import naming, relabel, finalize
from post_analysis.m5_dynamic_selected.refresh_presentation import canonicalize, legacy_path


def test_names_explain_rules_and_group_meanings():
    assert len(set(naming.FOLDERS.values())) == 8
    assert 'exploratory_test' in naming.FOLDERS['T']
    assert '1_percent' in naming.FOLDERS['R1']
    text = relabel.rewrite('C1 / C2 / C3; D / A0 / I; A2', relabel.rules('A2'))
    assert 'Selected / Active, unselected / Inactive' in text
    assert 'Held-out test dynamic gain > 0.001 nats/trial' in text
    assert naming.group_codes(pd.Series(['D', 'A0', 'I', 1, 2, 3])).tolist() == [1, 2, 3, 1, 2, 3]


def test_path_renaming_can_be_reopened_by_legacy_renderers():
    for vid in naming.FOLDERS:
        for relative in ('01_clustering_input/signed_feature_values.csv', 'selected_session_clusters.csv',
                         '04_groups/K3_report.pdf',
                         '04_groups/sequence_performance/kmeans_cluster_2_sequence_performance.pdf',
                         '07_hypothesis_followup/cluster_3/02_block_age.pdf',
                         'exploration/K3_history_alpha_by_cluster_parameters.csv'):
            legacy = f'{vid}/{relative}'
            display = finalize.rename_path(legacy, vid).replace(vid+'/', naming.FOLDERS[vid]+'/', 1)
            assert legacy_path(display) == legacy


def test_canonicalize_preserves_numeric_tables_and_reference_paths(tmp_path):
    source = tmp_path/'A1'
    source.mkdir()
    numeric = source/'values.csv'
    numeric.write_text('cluster_label,gain\n1,0.00123456789012345\n3,-0.01\n')
    before = numeric.read_bytes()
    selection = tmp_path/'00_selection'
    selection.mkdir()
    pd.DataFrame([dict(reference='04_clusters_K3/K3_report.pdf', figure='A1/04_groups/K3_report.pdf')]).to_csv(selection/'figure_coverage.csv', index=False)
    (tmp_path/'completion.json').write_text(json.dumps(dict(sha256={}, pdf_pages={})))
    canonicalize(tmp_path)
    assert (tmp_path/naming.FOLDERS['A1']/'values.csv').read_bytes() == before
    coverage = pd.read_csv(selection/'figure_coverage.csv').iloc[0]
    assert coverage.reference == '04_clusters_K3/K3_report.pdf'
    assert coverage.figure == naming.FOLDERS['A1']+'/04_groups/K3_report.pdf'
