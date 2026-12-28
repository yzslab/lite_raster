"""Check the standalone RGB session's public validation and graph reuse."""

import unittest

import torch

from lite_raster.fast_session import create_session


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FastSessionTest(unittest.TestCase):
    def setUp(self):
        self.session = create_session(32, 16, 16, init_pair_cap=4096)
        self.view = torch.eye(4)[None]
        self.intrinsics = torch.tensor([[[16., 0., 8.], [0., 16., 8.], [0., 0., 1.]]])
        self.center = torch.zeros(1, 3)
        self.target = torch.full((3, 16, 16), 128, dtype=torch.uint8)
        self.level = self.session.add_level(
            16, 16, self.view, self.intrinsics, self.center, [self.target], [],
        )

    def step(self, step, level=None, cameras=(0,), grad_scale=256., frequency=False, freq_threshold=.9):
        self.session.run_step(
            step, self.level if level is None else level, cameras, 0, 1., .25, .1,
            .35, .65, 0., grad_scale,
            1e-4, .001, .001, .001, .001, .001,
            .6, .9985, 1e-8, 1., 0., 0., 0., 0., -1.,
            False, False, frequency, .01, freq_threshold, 0., 0., .1, 0,
        )

    def test_rejects_invalid_level_and_schedule(self):
        with self.assertRaisesRegex(ValueError, "CUDA device 0"):
            create_session(32, 16, 16, device="cuda:1")
        with self.assertRaisesRegex(RuntimeError, "session dimensions"):
            self.session.add_level(17, 16, self.view, self.intrinsics, self.center, [self.target], [])
        with self.assertRaisesRegex(RuntimeError, "CHW"):
            self.session.add_level(16, 16, self.view, self.intrinsics, self.center, [self.target[0]], [])
        with self.assertRaisesRegex(RuntimeError, "Invalid training schedule range"):
            self.session.run_range(-1, 1)
        with self.assertRaisesRegex(RuntimeError, "Invalid RGB image level"):
            self.step(1, level=1)
        with self.assertRaisesRegex(RuntimeError, "batch of 1, 2 or 4"):
            self.step(1, cameras=(0, 0, 0))
        with self.assertRaisesRegex(RuntimeError, "Camera index out of range"):
            self.step(1, cameras=(1,))
        with self.assertRaisesRegex(RuntimeError, "record_workload"):
            self.session.workload()
        with self.assertRaisesRegex(RuntimeError, "Morton sort"):
            self.session.morton_sort(torch.zeros(1, 3))
        empty = torch.empty(0)
        with self.assertRaisesRegex(RuntimeError, "one rebind source"):
            self.session.rebind_all(empty, empty, empty, empty, 1, 1, False, False,
                                    False, False, False, False, 0)

    def test_graph_constants_and_control_ring_reuse(self):
        self.session.load_init(
            torch.tensor([[0., 0., 2.]]), torch.full((1, 3), -2.),
            torch.tensor([[1., 0., 0., 0.]]), torch.zeros(1, 1),
            torch.zeros(1, 1, 3), torch.zeros(1, 15, 3),
        )
        steps = 1027
        self.session.record_workload(steps)
        self.session.warmup()
        self.session.sync_torch_to_main()
        self.step(1)
        self.step(2, grad_scale=128.)
        self.step(3, frequency=True, freq_threshold=.9)
        self.step(4, frequency=True, freq_threshold=.7)
        for step in range(5, steps + 1):
            self.step(step)
        workload = self.session.workload()[1:]
        self.assertEqual(self.session.stats()[1:3], [4, steps])
        torch.testing.assert_close(workload[:, 0], torch.arange(1, steps + 1, dtype=workload.dtype))
        self.assertTrue(torch.all(workload[:, 3] == 0))
