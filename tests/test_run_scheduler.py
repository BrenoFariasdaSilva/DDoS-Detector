"""Exercise real spawn, reservation, failure and cancellation boundaries."""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import psutil

from utils.stacking import run_scheduler as scheduler
from utils.stacking.run_scheduler import RunBudget, RunTask, execute_runs, report_commit, report_phase


def _fit(task: RunTask) -> None:
    """Hold the first fit until the coordinator sees the second durable result."""
    from sklearn.tree import DecisionTreeClassifier

    directory, barrier, release = task.payload
    source = np.load(directory / 'data.npy', mmap_mode='r')
    report_phase('opened')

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
        self.tasks = [RunTask(i, None, 40, 10) for i in (2, 1)]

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
        tasks = [RunTask(i, payload, 40, 10) for i in (10, 6, 2)]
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
