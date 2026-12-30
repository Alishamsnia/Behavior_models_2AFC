import numpy as np
import pandas as pd
from post_analysis.m5_dynamic_selected import selection


def test_membership_uses_test_values_and_preserves_thresholds_and_activity():
    t = pd.DataFrame(dict(active_dynamic=[True]*7+[False],
        test_dynamic_gain=[0.,.001,.002,.005,.006,-.001,.00001,.1],
        test_sensory_gain=[.1,.1,.1,.1,.1,.1,-.1,.1],
        val_dynamic_gain=[100.]*8, val_ratio_dynamic_to_sensory=[100.]*8))
    t['test_ratio_dynamic_to_sensory']=t.test_dynamic_gain/t.test_sensory_gain.clip(lower=.001)
    got=selection.assign_groups(t.copy())
    for vid,kind,threshold,_ in selection.VARIANTS:
        expected=t.active_dynamic & t.test_dynamic_gain.gt(threshold)
        if kind=='ratio':
            expected=t.active_dynamic & t.test_dynamic_gain.gt(0) & t.test_ratio_dynamic_to_sensory.ge(threshold)
        np.testing.assert_array_equal(got[f'group_{vid}'],np.where(expected,1,np.where(t.active_dynamic,2,3)))
    np.testing.assert_array_equal(got.group_A4,got.group_T)
    changed=t.assign(val_dynamic_gain=-100.,val_ratio_dynamic_to_sensory=-100.)
    pd.testing.assert_frame_equal(got.filter(regex='^(group_|selected_)'),selection.assign_groups(changed).filter(regex='^(group_|selected_)'))
