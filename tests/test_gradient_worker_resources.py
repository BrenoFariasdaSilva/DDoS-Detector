import io
import os
import time
import unittest
from unittest.mock import patch

from training_progress import TrainingProgress
from utils.stacking.worker_resources import WorkerResourceSampler, worker_instant_snapshot


class GradientWorkerResourceTests(unittest.TestCase):
    def test_live_process(self):
        sampler = WorkerResourceSampler()
        deadline = time.monotonic() + .15
        while time.monotonic() < deadline:
            sum(range(1000))
        sample = sampler.sample()
        self.assertEqual(sample['worker_pid'], os.getpid())
        self.assertGreater(sample['worker_rss_bytes'], 0)
        self.assertGreater(sample['worker_cpu_percent'], 0)
        self.assertLessEqual(sample['system_cpu_percent'], 100)
        self.assertIsNone(worker_instant_snapshot()['worker_cpu_percent'])

    def test_unavailable_not_zero(self):
        with patch('utils.stacking.worker_resources.psutil.Process', side_effect=OSError):
            sample = WorkerResourceSampler().sample()
        self.assertIsNone(sample['worker_rss_bytes'])
        self.assertIsNone(sample['worker_cpu_percent'])

    def test_heartbeat_does_not_invent_eta(self):
        out = io.StringIO()
        progress = TrainingProgress('Full', 'Gradient Boosting', str, output_stream=out,
                                    total_units=3, unit_label='Stage', report_interval_seconds=1,
                                    estimated_total_seconds=100)
        with patch('training_progress.time.monotonic', side_effect=[0, 2, 4]):
            with progress:
                progress.report_unit(1)
                progress.report_heartbeat()
        self.assertIn('Completed Stages: 1/3', out.getvalue())
        self.assertIn('ETA: unavailable', out.getvalue().splitlines()[-1])
