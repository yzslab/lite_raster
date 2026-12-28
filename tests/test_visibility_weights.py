import unittest

import torch

from lite_raster import multi, rasterize_to_vis_aware_weights


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class VisibilityWeights(unittest.TestCase):
    def test_no_intersections(self):
        device = "cuda"
        offsets = torch.zeros((3, 1, 1), dtype=torch.int32, device=device)
        ids = torch.empty(0, dtype=torch.int32, device=device)
        pixels = torch.ones((3, 7, 9), device=device)
        for rows in (0, 7):
            centers = torch.empty((3, rows, 2), device=device)
            conics = torch.empty((3, rows, 3), device=device)
            opacity = torch.empty(rows, device=device)
            weights, hits = multi.rasterize_to_vis_aware_weights(centers, conics, opacity, 9, 7, 16, offsets, ids, pixels)
            self.assertEqual(weights.shape, (3, rows))
            self.assertEqual(hits.shape, weights.shape)
            self.assertFalse(weights.any())
            self.assertFalse(hits.any())

    def test_alpha_threshold_and_exclusive_termination(self):
        threshold = torch.tensor(1 / 255, device="cuda")
        below = torch.nextafter(threshold, torch.zeros_like(threshold))
        opacities = torch.stack((below, threshold, threshold.new_tensor(1.), threshold.new_tensor(.95)))
        centers = torch.full((1, 4, 2), .5, device="cuda")
        conics = torch.zeros((1, 4, 3), device="cuda")
        offsets = torch.zeros((1, 1, 1), device="cuda", dtype=torch.int32)
        ids = torch.arange(4, device="cuda", dtype=torch.int32)
        pixels = torch.full((1, 1, 1), 2., device="cuda")
        weights, hits = rasterize_to_vis_aware_weights(centers, conics, opacities, 1, 1, 16, offsets, ids, pixels)
        self.assertEqual(hits.tolist(), [[0, 1, 1, 0]])
        expected = torch.stack((threshold.new_zeros(()), 2 * threshold, 2 * .999 * (1 - threshold), threshold.new_zeros(())))
        torch.testing.assert_close(weights[0], expected)

    def test_view_specific_weights_with_empty_view_and_tile_masks(self):
        device = "cuda"
        centers = torch.tensor([[[.5, .5]], [[.5, .5]], [[.5, .5]], [[.5, .5]]], device=device)
        conics = torch.zeros((4, 1, 3), device=device)
        opacities = torch.tensor([[.5], [.25], [.5], [.5]], device=device)
        offsets = torch.tensor([[[0]], [[1]], [[1]], [[2]]], dtype=torch.int32, device=device)
        ids = torch.tensor([0, 2, 3], dtype=torch.int32, device=device)
        pixels = torch.tensor([[[2.]], [[5.]], [[0.]], [[8.]]], device=device)
        masks = torch.tensor([[[True]], [[True]], [[True]], [[False]]], device=device)
        weights, hits = rasterize_to_vis_aware_weights(centers, conics, opacities, 1, 1, (16, 8), offsets, ids,
                                                        pixels, masks)
        self.assertEqual(weights.tolist(), [[1.], [0.], [0.], [0.]])
        self.assertEqual(hits.tolist(), [[1], [0], [1], [0]])
        no_hits, hits = rasterize_to_vis_aware_weights(centers, conics, opacities, 1, 1, (16, 8), offsets, ids,
                                                        pixels, masks, return_hits=False)
        torch.testing.assert_close(weights, no_hits, rtol=0, atol=0)
        self.assertIsNone(hits)
        unaligned = torch.empty(centers.numel() + 1, device=device)[1:].view_as(centers).copy_(centers)
        self.assertTrue(unaligned.is_contiguous())
        self.assertNotEqual(unaligned.data_ptr() % 8, 0)
        retry, _ = rasterize_to_vis_aware_weights(unaligned, conics, opacities, 1, 1, (16, 8), offsets, ids, pixels, masks)
        torch.testing.assert_close(weights, retry, rtol=0, atol=0)

    def test_global_intersections_match_per_view_for_all_tile_shapes(self):
        device = "cuda"
        rng = torch.Generator(device=device).manual_seed(129)
        b, n, w, h = 4, 410, 33, 27
        view = torch.eye(4, device=device).repeat(b, 1, 1)
        view[:, 0, 3] = torch.tensor([0., .1, 40., -.1], device=device)
        intrinsics = torch.tensor([[32., 0., 16.], [0., 30., 13.], [0., 0., 1.]], device=device).repeat(b, 1, 1)
        pre = view, intrinsics, (w, h), -view[:, :3, 3].contiguous()
        means = torch.randn(n, 3, device=device, generator=rng) * .12
        means[:, 2] += 2.
        scales = torch.rand(n, 3, device=device, generator=rng) * .14 + .01
        quats = torch.randn(n, 4, device=device, generator=rng)
        opacity = torch.rand(n, device=device, generator=rng) * .75 + .1
        pixels = torch.rand(b, h, w, device=device, generator=rng) * torch.arange(1, b + 1, device=device)[:, None, None]
        projection, _, _ = multi.project(pre, means, scales, quats)

        for tile in ((8, 8), (8, 16), (16, 8), (16, 16)):
            with self.subTest(tile=tile):
                _, _, ids, offsets = multi.isect_encode_precise(pre, projection, opacity, tile)
                actual = rasterize_to_vis_aware_weights(*projection[1:4:2], opacity, w, h, tile, offsets, ids, pixels)
                for index in range(b):
                    one_proj = tuple(t[index:index + 1] if t is not None else None for t in projection)
                    one_pre = pre[0][index:index + 1], pre[1][index:index + 1], pre[2], pre[3][index:index + 1]
                    _, _, one_ids, one_offsets = multi.isect_encode_precise(one_pre, one_proj, opacity, tile)
                    ref = rasterize_to_vis_aware_weights(*one_proj[1:4:2], opacity, w, h, tile, one_offsets,
                                                        one_ids, pixels[index:index + 1])
                    torch.testing.assert_close(actual[0][index], ref[0][0], rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(actual[1][index], ref[1][0], rtol=0, atol=0)
