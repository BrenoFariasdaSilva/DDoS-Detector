"""Regression coverage for scientific dashboard corrections."""

import pandas as pd
import pytest


def test_native_ga_feature_payload():
    from Dashboards.research.features import feature_sets

    frame = pd.DataFrame({"features_list": ["[TotPkts,TotBytes,SrcRate]"]})
    assert feature_sets(frame) == {"0": {"TotPkts", "TotBytes", "SrcRate"}}
    assert feature_sets(pd.DataFrame({"features_list": ["[a,{b}]"]})) == {}
