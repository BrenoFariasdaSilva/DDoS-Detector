"""Exercise actual preparation and fitting across a staggered pair of spawned lanes."""

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pytest

from utils.stacking.run_demand import FitDemand
from utils.stacking.run_scheduler import RunBudget, RunTask, execute_runs, report_commit, report_phase, request_phase

_GROUP = ('Full Features', False, None)
_FIT = (*_GROUP, 'Decision Tree')


def _tree(task):
    from sklearn.tree import DecisionTreeClassifier

    root, rendezvous = task.payload
    request_phase(_GROUP)
    values = np.random.default_rng(41 + task.run_id).normal(size=(12000, 8))
    labels = values[:, 0] + values[:, 1] * values[:, 2] > 0
    request_phase(_FIT, train_rows=len(labels), test_rows=3000, dtype='float64')
    if rendezvous is not None:
        rendezvous.wait(timeout=45)
    model = DecisionTreeClassifier(random_state=41 + task.run_id)
    report_phase('fit')
    start = time.monotonic_ns()
    model.fit(values, labels)
    end = time.monotonic_ns()
    with (root / str(task.run_id)).open('x') as output:
        json.dump([os.getpid(), start, end, int(model.tree_.node_count), model.predict(values[:100]).tolist()], output)
        output.flush()
        os.fsync(output.fileno())
    report_commit(str(task.run_id))


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin'), reason='POSIX spawned Stacking evaluator')
@pytest.mark.parametrize(('heavy', 'pressure'), [(False, False), (True, False), (False, True)])
def test_initial_denial_rechecked_at_fresh_phase(tmp_path, monkeypatch, heavy, pressure):
    """A synthetic 1 GiB ceiling permits the second preparation only during the light fit."""
    mib = 2**20
    context = mp.get_context('spawn')
    barrier = None if heavy else context.Barrier(2)

    def demand(mb, phase):
        return FitDemand(mb * mib, 0, 0, 0, {'phase': phase}, mb * mib, 0, mb * mib, 0)

    stages = {_GROUP: demand(600, 'prepare'), _FIT: demand(800 if heavy else 400, 'fit')}
    tasks = [
        RunTask(run, (tmp_path, barrier), 600 * mib, details={'phase': 'prepare'}, phases=stages) for run in (6, 2)
    ]
    events: list[dict] = []
    from utils.stacking import run_scheduler

    probes: list[float] = []
    limits = RunBudget(1024 * mib, 32 * mib, 2)

    def budget(*args):
        if any(e["state"] == "phase_granted" and e["phase"] == "fit" for e in events):
            probes.append(time.monotonic())
        # No worker sends a new request while blocked at the barrier.
        return limits if probes and probes[-1] - probes[0] >= 0.5 else RunBudget(900 * mib, 32 * mib, 2)

    if pressure:
        monkeypatch.setattr(run_scheduler, "_budget", budget)
        monkeypatch.setattr(run_scheduler, "_interpreter_bytes", lambda: 0)
    execute_runs(
        tasks,
        _tree,
        config={},
        refresh=lambda t: t,
        scratch_dir=tmp_path,
        on_event=events.append,
        budget=None if pressure else limits,
    )
    if pressure:
        assert 2 <= len(probes) < 20 and probes[-1] - probes[0] >= 0.5

    def ids(state):
        return [e['run_id'] for e in events if e['state'] == state]

    assert ids('reserved') == [2, 6] and ids('staggered') == [2]
    assert ids('waiting')[0] == 6 and sorted(ids('committed')) == [2, 6]
    assert sorted(ids('completed')) == [2, 6] and not ids('phase_denied')
    first, second = [json.loads((tmp_path / str(i)).read_text()) for i in (2, 6)]
    assert first[0] != second[0]
    overlap = min(first[2], second[2]) - max(first[1], second[1])
    if heavy:
        assert overlap <= 0
        assert events.index(next(e for e in events if e['state'] == 'completed')) < events.index(
            next(e for e in events if e['state'] == 'reserved' and e['run_id'] == 6)
        )
    else:
        assert overlap > 0
        assert [e['resources']['active_workers'] for e in events if e['state'] == 'reserved'] == [0, 1]
    for run, observed in zip((2, 6), (first, second), strict=True):
        from sklearn.tree import DecisionTreeClassifier

        values = np.random.default_rng(41 + run).normal(size=(12000, 8))
        model = DecisionTreeClassifier(random_state=41 + run).fit(
            values, values[:, 0] + values[:, 1] * values[:, 2] > 0
        )
        assert observed[3:] == [model.tree_.node_count, model.predict(values[:100]).tolist()]
