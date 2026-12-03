"""Regression coverage for scientific dashboard corrections."""

import pandas as pd
import pytest


def test_native_ga_feature_payload():
    from Dashboards.research.features import feature_sets

    frame = pd.DataFrame({"features_list": ["[TotPkts,TotBytes,SrcRate]"]})
    assert feature_sets(frame) == {"0": {"TotPkts", "TotBytes", "SrcRate"}}
    assert feature_sets(pd.DataFrame({"features_list": ["[a,{b}]"]})) == {}


def test_ranked_rows_are_not_independent_selections():
    from Dashboards.research.features import feature_sets

    frame = pd.DataFrame({"feature_name": ["a", "b", "c"], "selected": [True, True, False],
                          "best_features": ['["a","b"]'] * 3})
    assert list(feature_sets(frame).values()) == [{"a", "b"}]
    frame.loc[0, "best_features"] = '["c"]'
    assert not feature_sets(frame)
