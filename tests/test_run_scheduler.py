"""Exercise real spawn, reservation, failure and cancellation boundaries."""

from __future__ import annotations

from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import psutil

from utils.stacking import run_scheduler as scheduler
from utils.stacking.run_budget import AdmissionError
from utils.stacking.run_demand import FitDemand
from utils.stacking.run_scheduler import RunBudget, RunTask, execute_runs, report_commit, report_phase, request_phase

_GROUP = ('Full Features', False, 0.5)
_LIGHT = (*_GROUP, 'Decision Tree')
_HEAVY = (*_GROUP, 'Random Forest')


def _demand(memory: int, scratch: int = 0) -> FitDemand:
    return FitDemand(memory, scratch, 0, 0, {}, memory, scratch, memory, scratch)


def _phase_fit(task: RunTask) -> None:
    """Reach the larger allocation while the other worker still owns its grant."""
    directory, barrier, release, recovered = task.payload
    if not recovered and task.phases:
        raise AssertionError('the owner sent the phase table over IPC')
    request_phase(_GROUP)
    if not recovered:
        request_phase(_LIGHT, train_rows=144, test_rows=24, dtype='float32')
        (directory / f'light-{task.run_id}').touch(exist_ok=False)
        report_commit('light')
        barrier.wait(timeout=10)
    if task.run_id == 6:
        if not release.wait(timeout=10):
            raise RuntimeError('coordinator never saw the pressure conflict')
        return
    request_phase(_HEAVY, train_rows=144, test_rows=24, dtype='float32')
    (directory / 'heavy').touch(exist_ok=False)
    report_commit('heavy')


def _fit(task: RunTask) -> None:
    """Hold the first fit until the coordinator sees the second durable result."""
    from sklearn.tree import DecisionTreeClassifier

    directory, barrier, release = task.payload
    source = np.load(directory / 'data.npy', mmap_mode='r')
    report_phase('opened')
    request_phase(_GROUP)
    request_phase(_LIGHT)

    class SynchronizedTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None, check_input=True):
            report_phase('fit')
            barrier.wait(timeout=15)
            if task.run_id == 2 and not release.wait(timeout=15):
                raise RuntimeError('coordinator did not observe the first commit')
            return super().fit(X, y, sample_weight=sample_weight, check_input=check_input)

    model = SynchronizedTree(random_state=41 + task.run_id).fit(source[:, :-1], source[:, -1])
    with (directory / str(task.run_id)).open('xb') as handle:
        handle.write(model.predict(source[:, :-1]).tobytes())
        handle.flush()
        os.fsync(handle.fileno())
    report_commit(f'tree-{task.run_id}')


def _deferred_prediction(task: RunTask) -> None:
    ready, deferred, persisted = task.payload
    if task.run_id == 1:
        request_phase(_LIGHT, train_rows=10, test_rows=2, dtype='float64')
        ready.set()
        if not deferred.wait(15):
            raise TimeoutError('peer did not release its denied grant')
        report_phase('prediction_shared_input')
        if not persisted.wait(15):
            raise TimeoutError('peer remained deferred during prediction')
        report_commit('first')
    else:
        if not ready.wait(15):
            raise TimeoutError('first fit did not start')
        request_phase(_HEAVY, train_rows=10, test_rows=2, dtype='float64')
        report_commit('second')


def _backfill_fit(task: RunTask) -> None:
    """Use the same pending identity after its lighter sibling completes."""
    if len(task.payload) == 4:
        request_phase(task.payload[3], train_rows=10, test_rows=2, dtype='float64')
        report_commit('alternative')
    else:
        _deferred_prediction(task)


def _infeasible(task: RunTask) -> None:
    request_phase(_HEAVY)
    report_commit('unsafe')


def _record(task: RunTask) -> None:
    report_commit(str(task.run_id))


def _fault(task: RunTask) -> None:
    if task.run_id == 1:
        if task.payload == 'exit':
            os._exit(0)
        if task.payload == 'oom':
            raise MemoryError('injected')
        if task.payload == 'error':
            raise ValueError('injected')
    time.sleep(12)
    raise AssertionError('cancellation deadline exceeded')


def _orphan_probe(task: RunTask) -> None:
    (task.payload / str(task.run_id)).write_text(str(os.getpid()))
    time.sleep(15)


def _lose_owner(directory: Path) -> None:
    def disconnect(event: dict) -> None:
        if event['state'] == 'active' and event['run_id'] == 2:
            until = time.monotonic() + 8
            while time.monotonic() < until:
                if all((directory / str(i)).exists() for i in (1, 2)):
                    os._exit(33)
                time.sleep(0.02)
            raise TimeoutError('workers did not become ready')

    execute_runs(
        [RunTask(i, directory, 1) for i in (1, 2)],
        _orphan_probe,
        config={},
        refresh=lambda t: t,
        scratch_dir=directory,
        on_event=disconnect,
        budget=RunBudget(2, 2, 2),
    )


class SchedulerTests(unittest.TestCase):
    """Keep owner-only decisions observable without transporting cache state."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.events: list[dict] = []
        self.tasks = [RunTask(i, None, 40, 10, resident_bytes=20) for i in (2, 1)]

    def schedule(self, tasks, evaluate=_record, **options) -> None:
        execute_runs(
            tasks,
            evaluate,
            config=options.pop('config', {}),
            refresh=options.pop('refresh', lambda t: t),
            scratch_dir=self.directory,
            execution_id='bounded',
            on_event=options.pop('on_event', self.events.append),
            shared_bytes=20,
            budget=options.pop('budget', RunBudget(100, 20, 2)),
            **options,
        )

    def test_unavailable_inline_reporter_preserves_evaluation(self):
        """Failure to start an optional reporter must not interrupt prediction."""

        def predict(task):
            report_phase('prediction')
            report_phase('metrics')
            report_commit('done')

        with patch.object(threading.Thread, 'start', side_effect=RuntimeError("can't start new thread")):
            self.schedule(self.tasks[:1], predict)
        self.assertEqual(self.runs('committed'), [2])

    def test_inline_prediction_timer_stops_before_metrics(self):
        """An isolated evaluator has no polling coordinator to report progress."""
        seen = threading.Event()

        def observe(event):
            self.events.append(event)
            if event['state'] == 'heartbeat':
                seen.set()

        def predict(task):
            report_phase('prediction')
            self.assertTrue(seen.wait(1))
            report_phase('metrics')
            self.assertEqual(self.events[-1]['state'], 'metrics')
            report_commit('done')

        config = {'evaluation': {'training_progress_interval_minutes': 0.01 / 60}}
        self.schedule(self.tasks[:1], predict, config=config, on_event=observe)
        self.assertEqual([e['state'] for e in self.events[-3:]], ['metrics', 'committed', 'completed'])

    def test_drained_prefix_is_inactive_after_tail_refusal(self) -> None:
        """A refused continuation cannot keep a finished evaluator in the active count."""
        retry = iter([RunTask(2, None, 1), RunTask(2, None, 50), None])
        self.schedule(
            [RunTask(2, None, 60), RunTask(6, None, 1)],
            budget=RunBudget(25, 20, 2),
            on_refusal=lambda *_: next(retry),
            on_drained=lambda _: RunTask(2, None, 50),
        )
        self.assertEqual(self.runs('committed'), [2, 6])
        self.assertEqual([e['resources']['active_workers'] for e in self.events if e['state'] == 'reserved'], [0, 0])

    def runs(self, state: str) -> list[int]:
        return [event['run_id'] for event in self.events if event['state'] == state]

    def test_nested_estimator_jobs_and_watcher_reserve(self) -> None:
        models = {'ft_transformer': {'torch_threads': 3, 'data_loader_workers': 2}}
        config = {'models': models, 'stacking': {'enabled_classifiers': ['FT-Transformer']}}
        self.assertEqual(scheduler._lane_cpus(config, 6), 5)
        with patch.dict(os.environ, {'DDOS_KNN_NATIVE_THREADS': '4'}):
            self.assertEqual(scheduler._lane_cpus({'stacking': {'enabled_classifiers': ['KNN']}}, 6), 4)
        disabled = {'models': models, 'stacking': {'enabled_classifiers': ['Random Forest']}}
        self.assertEqual(scheduler._lane_cpus(disabled, 6), 1)
        settings = {'memory_watcher': {'system_memory_threshold_percent': 0}}
        self.assertEqual(scheduler._budget(settings, self.directory).memory_bytes, 0)

    def test_cached_and_single_do_not_create_process_context(self) -> None:
        with patch.object(mp, 'get_context', side_effect=AssertionError('unexpected IPC')):
            self.schedule([])
            self.schedule(self.tasks, refresh=lambda t: None)
            self.schedule([self.tasks[0]])
        self.assertEqual(self.runs('cached'), [1, 2])
        self.assertEqual(self.runs('committed'), [2])
        self.assertEqual({event['pid'] for event in self.events}, {os.getpid()})

    def test_impossible_reservations_and_invalid_descriptors_fail_before_start(self) -> None:
        with patch.object(mp, 'get_context', side_effect=AssertionError('unexpected IPC')):
            with self.assertRaisesRegex(RuntimeError, 'memory capacity'):
                self.schedule(self.tasks, budget=RunBudget(59, 20, 2))
            with self.assertRaisesRegex(RuntimeError, 'scratch capacity'):
                self.schedule(self.tasks, budget=RunBudget(100, 9, 2))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                self.schedule(self.tasks * 2)
            with self.assertRaisesRegex(TypeError, 'ndarray'):
                self.schedule([*self.tasks, RunTask(3, {'bad': np.arange(6)}, 1)])
            with self.assertRaisesRegex(ValueError, 'identity'):
                self.schedule(self.tasks, refresh=lambda t: RunTask(4, None, 1))
        self.assertFalse(self.runs('active'))

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_overlapping_fits_reversed_commits_and_queue_refresh(self) -> None:
        context = mp.get_context('spawn')
        release = context.Event()
        payload = (self.directory, context.Barrier(2), release)
        phases = {_GROUP: _demand(40, 10), _LIGHT: _demand(40, 10)}
        tasks = [RunTask(i, payload, 40, 10, phases=phases) for i in (10, 6, 2)]
        data = np.random.default_rng(42).integers(0, 4, size=(2000, 9))
        data[:, -1] = data[:, 0] ^ data[:, 1]
        np.save(self.directory / 'data.npy', data)

        def observe(event: dict) -> None:
            self.events.append(event)
            if event['state'] == 'committed' and event['run_id'] == 6:
                self.assertEqual((self.directory / '6').read_bytes(), data[:, -1].tobytes())
                self.assertFalse((self.directory / '2').exists())
                release.set()

        def refresh(task: RunTask) -> RunTask | None:
            if task.run_id == 10:
                self.assertTrue(release.is_set())
                return None
            return task

        self.schedule(tasks, _fit, on_event=observe, refresh=refresh)
        self.assertEqual(self.runs('reserved'), [2, 6])
        self.assertEqual(self.runs('committed'), [6, 2])
        self.assertEqual(self.runs('cached'), [10])
        self.assertIn(10, self.runs('waiting'))
        self.assertCountEqual(self.runs('phase_granted'), [2, 2, 6, 6])
        self.assertCountEqual(self.runs('opened'), [2, 6])
        self.assertCountEqual(self.runs('fit'), [2, 6])
        self.assertEqual({e['execution_id'] for e in self.events}, {'bounded'})
        pids = {e['pid'] for e in self.events if e['state'] == 'active'}
        self.assertEqual(len(pids), 2)
        self.assertNotIn(os.getpid(), pids)

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_constrained_admission_releases_every_reservation(self) -> None:
        for budget, config, reason in (
            (RunBudget(99, 20, 2), {}, 'memory capacity'),
            (RunBudget(100, 19, 2), {}, 'scratch capacity'),
            (RunBudget(100, 20, 2), {'evaluation': {'n_jobs': -1}}, 'CPU capacity'),
            (RunBudget(100, 20, 2), {'evaluation': {'feature_extraction_n_jobs': 2}}, 'CPU capacity'),
            (RunBudget(100, 20, 2, 1), {}, 'worker limit'),
        ):
            with self.subTest(reason=reason, config=config):
                self.events.clear()
                self.schedule(self.tasks, budget=budget, config=config)
                self.assertEqual(self.runs('committed'), [1, 2])
                self.assertEqual([e['reason'] for e in self.events if e['state'] == 'waiting'], [reason])
                states = [e['state'] for e in self.events]
                self.assertLess(states.index('completed'), states.index('reserved', states.index('reserved') + 1))

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_typed_oom_error_and_silent_exit_cancel_sibling(self) -> None:
        for fault, error in (('oom', MemoryError), ('error', RuntimeError), ('exit', RuntimeError)):
            with self.subTest(fault=fault):
                self.events.clear()
                with self.assertRaisesRegex(error, 'Run 1'):
                    self.schedule([RunTask(i, fault, 40) for i in (1, 2)], _fault)
                self.assertEqual(self.runs('failed'), [1])
                self.assertEqual(self.runs('cancelled'), [2])
                self.assertFalse(any(p.name.startswith('Stacking-Run-') for p in mp.active_children()))

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_cancellation_restores_handlers_and_reaps(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.getsignal(sig)

            def cancel(event: dict) -> None:
                if event['state'] == 'active':
                    os.kill(os.getpid(), sig)

            with self.assertRaises(KeyboardInterrupt):
                self.schedule(self.tasks, _fault, on_event=cancel)
            self.assertEqual(signal.getsignal(sig), previous)
            self.assertFalse(any(p.name.startswith('Stacking-Run-') for p in mp.active_children()))

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_parent_loss_terminates_workers(self) -> None:
        owner = mp.get_context('spawn').Process(target=_lose_owner, args=(self.directory,))
        owner.start()
        try:
            owner.join(12)
            self.assertEqual(owner.exitcode, 33)
            workers = [int((self.directory / str(i)).read_text()) for i in (1, 2)]
            deadline = time.monotonic() + 5
            for pid in workers:
                while psutil.pid_exists(pid) and time.monotonic() < deadline:
                    try:
                        if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                            break
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(0.02)
                else:
                    self.assertFalse(psutil.pid_exists(pid))
        finally:
            if owner.is_alive():
                owner.kill()
                owner.join(2)
            owner.close()

    def test_sparse_inline_fallback_avoids_interpreter_overhead(self) -> None:
        tasks = [RunTask(i, None, 50) for i in (6, 2)]
        with patch.object(mp, 'get_context', side_effect=AssertionError('unexpected IPC')):
            self.schedule(tasks, budget=RunBudget(55, 20, 2, interpreter_bytes=10))
        self.assertEqual(self.runs('fallback'), [2])
        self.assertEqual(self.runs('committed'), [2, 6])
        self.assertEqual(self.runs('completed'), [2, 6])
        self.assertTrue(all(e['inline'] for e in self.events if e['state'] == 'reserved'))

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_suspended_phase_drains_peers_and_replans_from_durable_commits(self) -> None:
        context = mp.get_context('spawn')
        release = context.Event()
        payload = (self.directory, context.Barrier(2), release, False)
        phases = {_GROUP: _demand(30), _LIGHT: _demand(40), _HEAVY: _demand(120)}
        tasks = [RunTask(i, payload, 30, phases=phases) for i in (6, 2)]
        observed = []

        def refine(task, key, train, test, dtype):
            observed.append((task.run_id, key, train, test, dtype))
            return _demand(85 if key == _HEAVY else 40)

        def observe(event):
            self.events.append(event)
            if event['state'] == 'phase_denied':
                self.assertEqual(event['resources']['required_memory_bytes'], 125)
                self.assertFalse((self.directory / 'heavy').exists())
                release.set()

        def refresh(task):
            if (self.directory / f'light-{task.run_id}').exists():
                self.assertIn(6, self.runs('completed'))
                return replace(task, payload=(*payload[:3], True))
            return task

        self.schedule(tasks, _phase_fit, refresh=refresh, refine=refine, on_event=observe)
        self.assertEqual(self.runs('phase_denied'), [2])
        self.assertEqual(self.runs('deferred'), [2])
        self.assertEqual(self.runs('reserved'), [2, 6, 2])
        self.assertEqual(self.runs('completed'), [6, 2])
        self.assertEqual([e['identity'] for e in self.events if e['state'] == 'committed'], ['light', 'light', 'heavy'])
        self.assertEqual(observed.count((2, _HEAVY, 144, 24, 'float32')), 2)
        self.assertTrue((self.directory / 'heavy').exists())
        self.assertFalse(any(p.name.startswith('Stacking-Run-') for p in mp.active_children()))

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_denied_fit_can_resume_after_peer_releases_duplicate_input(self):
        """Restart a reaped evaluator once, during a peer's observable prediction."""
        context = mp.get_context('spawn')
        payload = (context.Event(), context.Event(), context.Event())
        phases = {
            _LIGHT: replace(_demand(70), details={'phase': 'fit', 'retained_input_bytes': 30}),
            _HEAVY: _demand(60),
        }
        tasks = [RunTask(i, payload, 20, phases=phases) for i in (1, 2)]

        def observe(event):
            self.events.append(event)
            if event['state'] == 'deferred':
                payload[1].set()
            if 2 in self.runs('committed') and 1 in self.runs('heartbeat'):
                payload[2].set()

        config = {'evaluation': {'training_progress_interval_minutes': 0.1 / 60}}
        self.schedule(tasks, _deferred_prediction, on_event=observe, config=config)
        beats = [e for e in self.events if e['state'] == 'heartbeat']
        self.assertTrue(beats)
        self.assertTrue(all(e['phase'] == 'prediction' and e['reserved_private_bytes'] == 40 for e in beats))
        self.assertEqual(self.runs('deferred'), [2])
        self.assertEqual(self.runs('reserved'), [1, 2, 2])
        self.assertEqual(self.runs('committed'), [2, 1])

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_backfill_after_fit_refusal_preserves_original(self):
        """A denied fit exits before a different identity starts. The original remains first on resume."""
        context = mp.get_context('spawn')
        payload = (context.Event(), context.Event(), context.Event())
        other = (*_GROUP, 'KNN')
        phases = {_LIGHT: _demand(70), _HEAVY: _demand(60), other: _demand(25)}
        tasks = [RunTask(i, payload, 20, phases=phases) for i in (1, 2)]

        def alternatives(task):
            self.assertEqual(task.run_id, 2)
            # Refuse the same combination lock, a shared preparation bottleneck and an unaffordable fit.
            for key, prepare, fit in ((_LIGHT, 20, 20), (other, 31, 20), (other, 20, 31), (other, 20, 25)):
                proposal = replace(task, payload=(*payload, key), private_bytes=prepare)
                yield key, proposal, replace(proposal, private_bytes=fit)

        def observe(event):
            self.events.append(event)
            if event['state'] == 'deferred':
                payload[1].set()
            if event.get('identity') == 'alternative':
                payload[2].set()

        self.schedule(tasks, _backfill_fit, on_event=observe, alternatives=alternatives)
        self.assertEqual(self.runs('backfill'), [2])
        attempts = next(e['attempts'] for e in self.events if e['state'] == 'backfill')
        self.assertEqual(
            [a['reason'] for a in attempts],
            ['combination lock', 'memory lower bound', 'memory lower bound', ''],
        )
        self.assertEqual(attempts[-1]['fit_bytes'], 25)
        self.assertEqual(self.runs('phase_denied'), [2])
        self.assertEqual(self.runs('slice_completed'), [2])
        self.assertEqual(
            [e['identity'] for e in self.events if e['state'] == 'committed'], ['alternative', 'first', 'second']
        )

    def test_pressure_rechecked_before_grant_and_never_swallowed(self) -> None:
        phases = {_GROUP: _demand(10), _LIGHT: _demand(25, 8)}
        task = RunTask(6, None, 10, phases=phases)

        def fit(task):
            request_phase(_GROUP)
            report_commit('prior')
            try:
                request_phase(_LIGHT)
            except Exception:
                report_commit('caught')
            report_commit('unsafe')

        for fresh, reason in [(RunBudget(24, 20, 2), 'memory'), (RunBudget(100, 7, 2), 'scratch')]:
            with self.subTest(reason=reason):
                self.events.clear()
                with patch.object(scheduler, '_budget', side_effect=[RunBudget(100, 20, 2)] * 2 + [fresh]):
                    with self.assertRaisesRegex(AdmissionError, f'{reason} capacity.*bytes.*GiB'):
                        self.schedule([task], fit, budget=None)
                self.assertEqual(self.runs('phase_granted'), [6])
                self.assertEqual(self.runs('phase_denied'), [6])
                self.assertEqual(self.runs('failed'), [6])
                self.assertFalse(self.runs('completed'))
                self.assertEqual([e['identity'] for e in self.events if e['state'] == 'committed'], ['prior'])

    def test_fresh_headroom_can_grow_but_stale_credit_cannot_authorize(self) -> None:
        demand = replace(_demand(80), details={'live_fit_bytes': 30})
        task = RunTask(2, None, 10, phases={_LIGHT: demand})

        def fit(task):
            request_phase(_LIGHT)
            report_commit('fit')

        for final, allowed in [(80, True), (79, False)]:
            with self.subTest(final=final):
                self.events.clear()
                with (
                    patch.object(scheduler, '_budget', side_effect=[RunBudget(n, 10, 1) for n in (10, final)]),
                    patch.object(scheduler, 'observed_private', side_effect=[100, 130, 0]),
                ):
                    if allowed:
                        self.schedule([task], fit, budget=None)
                        self.assertEqual(self.runs('completed'), [2])
                    else:
                        with self.assertRaisesRegex(AdmissionError, 'requires 80 bytes'):
                            self.schedule([task], fit, budget=None)
                        self.assertFalse(self.runs('committed'))

    def test_platform_restriction_does_not_affect_single_selection(self) -> None:
        with patch.object(sys, 'platform', 'win32'):
            with self.assertRaisesRegex(RuntimeError, 'require Linux or macOS'):
                self.schedule(self.tasks)
            self.schedule(self.tasks[:1])
        self.assertEqual(self.runs('completed'), [2])

    @unittest.skipUnless(sys.platform in ('linux', 'darwin'), 'requires POSIX run workers')
    def test_no_progress_retry_is_bounded_and_never_marks_completion(self) -> None:
        tasks = [RunTask(i, None, 30, phases={_HEAVY: _demand(101)}) for i in (6, 2)]
        with self.assertRaisesRegex(AdmissionError, 'Run 2.*101 bytes'):
            self.schedule(tasks, _infeasible)
        self.assertEqual(self.runs('reserved'), [2, 6, 2])
        self.assertCountEqual(self.runs('deferred'), [2, 6])
        self.assertEqual(self.runs('failed'), [2])
        self.assertEqual(self.runs('cancelled'), [6])
        self.assertFalse(self.runs('completed') or self.runs('committed'))

    def test_inline_probe_error_escapes_classifier_exception_handler(self) -> None:
        task = RunTask(2, None, 10, phases={_HEAVY: _demand(30)})

        def classifier(task):
            try:
                request_phase(_HEAVY)
            except Exception:
                report_commit('swallowed')

        probes = [RunBudget(100, 20, 2), AdmissionError('invalid cgroup usage')]
        with patch.object(scheduler, '_budget', side_effect=probes):
            with self.assertRaisesRegex(AdmissionError, 'invalid cgroup usage'):
                self.schedule([task], classifier, budget=None)
        self.assertEqual(self.runs('failed'), [2])
        self.assertFalse(self.runs('committed') or self.runs('completed'))


def test_prediction_and_wait_cadence():
    """Ignore byte jitter, preserve new reasons, and never replay missed ticks."""
    progress = scheduler._Progress({})
    for run, reason in ((1, 'prediction'), (2, 'memory capacity')):
        assert progress.update(run, (reason,), 0) == 0
        for now in (60, 899):
            assert progress.update(run, (reason,), now) is None
        assert progress.update(run, (reason,), 900) == 900
        assert progress.update(run, (reason,), 1800) == 1800
        assert progress.update(run, (reason,), 4100) == 4100
        assert progress.update(run, (reason,), 4101) is None
        assert progress.update(run, ('scratch capacity',), 4102) == 0
        progress.clear(run)
        assert progress.update(run, (reason,), 4103) == 0


def test_human_lifecycle(capsys):
    """Expose only bounded labels and simultaneous capacity observations."""
    from utils.stacking.run_context import scope
    from utils.stacking.run_sinks import contextual_streams

    with scope(run_id=1, phase='evaluation'), contextual_streams():
        scheduler.emit(
            'private',
            1,
            'heartbeat',
            phase='prediction',
            elapsed_seconds=900,
            identity='["combined","private","test",0.5,[], "optimized","Full Features","KNN"]',
        )
        scheduler.emit(
            'private',
            2,
            'waiting',
            reason='memory capacity',
            retry='two seconds',
            resources=dict(
                required_memory_bytes=155872094848,
                available_memory_bytes=115897382912,
                details=dict(peak_phase='scale', classifier='XGBoost', feature_set='GA Features', augmentation_ratio=0),
            ),
        )
        scheduler.emit('private', 1, 'committed', committed=1)
    output = capsys.readouterr().out
    assert 'private' not in output and '{' not in output
    prediction, waiting, committed = output.splitlines()
    assert (
        prediction
        == '[RUN 1][PREDICTION] KNN | Full Features | Optimized | 50% | Elapsed 15m | Row progress unavailable'
    )
    assert waiting.startswith('[RUN 2][WAITING] XGBoost | GA Features | 0% | Scaling')
    assert 'Need 145.167 GiB | Available 107.938 GiB | Short 37.229 GiB' in waiting
    assert committed == '[RUN 1][COMMITTED] Committed 1'


def test_elapsed_duration_units(capsys):
    """Waiting and prediction use the same compact elapsed units."""
    for seconds, expected in (
        (0.125, '0.125s'),
        (59, '59s'),
        (60, '1m'),
        (3599, '59m 59s'),
        (3600, '1h'),
        (600 * 60, '10h'),
        (661 * 60 + 6, '11h 1m 6s'),
        (86399, '23h 59m 59s'),
        (86400, '1d'),
        (2 * 86400 + 3723, '2d 1h 2m 3s'),
    ):
        scheduler.emit('private', 2, 'waiting', elapsed_seconds=seconds, retry='two seconds')
        scheduler.emit('private', 1, 'heartbeat', phase='prediction', elapsed_seconds=seconds)
        waiting, prediction = capsys.readouterr().out.splitlines()
        assert waiting.endswith(f'Elapsed {expected} | Retry on two seconds')
        assert prediction.endswith(f'Elapsed {expected} | Row progress unavailable')
