"""Native producer contracts and scientific regression probes."""
import pandas as pd
import pytest


def test_native_observation_scope():
    from Dashboards.research.runtime_coverage import same_plan_scope
    plan = "D/Stacking/Dashboard_Plans/a.plan_meta.json"
    assert same_plan_scope(plan, "D/Stacking/Statistics/Within_Runs/Observations.csv")
    assert not same_plan_scope(plan, "D/Stacking/Statistics/Observations.csv")
    assert not same_plan_scope(plan, "Other/Stacking/Statistics/Within_Runs/Observations.csv")
