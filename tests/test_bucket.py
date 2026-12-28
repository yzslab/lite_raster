"""Bucket checkpoints, paired RGB arithmetic and mixed-map adjoints."""
import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import torch

import lite_raster as single
from lite_raster import Mode, multi


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class BucketReplay(unittest.TestCase):
    def test_px2_dispatch_requires_matching_alpha_cap_and_outputs(self):
        from lite_raster import px2, raster

        for notice in (raster._notice_px2_route, raster._warn_px2_alpha_cap):
            notice.cache_clear()
            self.addCleanup(notice.cache_clear)

        inputs, K, offsets, ids = self.scene(4, 3)
        cases = (
            (0.99, Mode.ALPHA | Mode.HIT, True),
            (0.999, Mode.ALPHA | Mode.HIT, False),
            (0.99, Mode.ALPHA | Mode.EXPECTED, False),
        )
        for cap, flags, uses_px2 in cases:
            console = StringIO()
            with self.subTest(cap=cap, flags=flags), patch.object(
                px2, "rasterize_batch", wraps=px2.rasterize_batch,
            ) as dispatch, redirect_stdout(console), warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter("always")
                for _ in range(2):
                    xy = inputs[0].detach().requires_grad_()
                    output = multi.rasterize(
                        xy, *inputs[1:], K, offsets, ids, (19, 21), flags,
                        backward_impl="px2", bucket_alpha_cap=cap,
                    )
                    self.assertIsNotNone(output.alpha)
                    if flags & Mode.EXPECTED:
                        self.assertIsNotNone(output.exp_depth)
                    output.render.sum().backward()
                    self.assertTrue(torch.isfinite(xy.grad).all())
                self.assertEqual(dispatch.call_count, 2 if uses_px2 else 0)
                self.assertEqual(console.getvalue().count("PX2 -> Bucket (requested raster outputs EXPECTED)"),
                                 int(bool(flags & Mode.EXPECTED)))
                alpha_notices = [notice for notice in notices if "PX2 requires bucket_alpha_cap=0.99" in str(notice.message)]
                self.assertEqual(len(alpha_notices), int(cap != .99))

    def test_reference_alpha_cap_rgb_and_maps(self):
        for b in (1,4):
            for flags in (Mode.ALPHA, Mode.ALPHA | Mode.EXPECTED):
                d = "cuda"
                xy = torch.full((b,1,2),.5,device=d)
                conic = torch.tensor([1.,0.,1.],device=d).repeat(b,1,1)
                opacity = torch.ones(b,1,device=d,requires_grad=True)
                color = torch.full((b,1,3),.75,device=d,requires_grad=True)
                depth = torch.full((b,1),2.,device=d)
                bg = torch.full((b,3),.25,device=d)
                K = torch.eye(3,device=d).repeat(b,1,1)
                offsets = torch.arange(b,device=d,dtype=torch.int32).reshape(b,1,1)
                ids = torch.arange(b,device=d,dtype=torch.int32)
                api = single if b == 1 else multi
                def layout(t):
                    return t.squeeze(0) if b == 1 else t
                out = api.rasterize(layout(xy),layout(conic),layout(opacity),layout(color),layout(depth),None,None,
                                    layout(bg),layout(K),layout(offsets),ids,(1,1),flags,
                                    backward_impl="bucket",bucket_alpha_cap=.99)
                torch.testing.assert_close(out.alpha,torch.full_like(out.alpha,.99))
                torch.testing.assert_close(out.render,torch.full_like(out.render,.745))
                adjoint = out.render.sum()+out.alpha.sum()
                if flags & Mode.EXPECTED:
                    torch.testing.assert_close(out.exp_depth,torch.full_like(out.exp_depth,2.))
                    adjoint += out.exp_depth.sum()
                grad_opacity,grad_color = torch.autograd.grad(adjoint,(opacity,color))
                torch.testing.assert_close(grad_opacity,torch.zeros_like(grad_opacity))
                torch.testing.assert_close(grad_color,torch.full_like(grad_color,.99))

    def scene(self, b, channels, n=193, tile=(16, 16)):
        torch.manual_seed(123)
        device = "cuda"
        xy = torch.randn(b, n, 2, device=device) * 7 + 12
        conic = torch.rand(b, n, 3, device=device) * .025
        conic[..., 0] += .025
        conic[..., 2] += .025
        conic[..., 1] *= .3
        opacity = torch.rand(b, n, device=device) * .09 + .008
        color = torch.randn(b, n, channels, device=device) * .2 + .5
        z = torch.rand(b, n, device=device) * 2 + 1
        plane = torch.rand(b, n, 3, device=device) * .02
        plane[..., 2] += z
        normal = torch.nn.functional.normalize(torch.randn(b, n, 3, device=device), dim=-1)
        bg = torch.rand(b, channels, device=device)
        K = torch.tensor([[55., 0., 10.], [0., 57., 10.], [0., 0., 1.]], device=device).repeat(b, 1, 1)
        K[:, 0, 0] += 3 * torch.arange(b, device=device)
        # Empty, unaligned, full and multiple-bucket tile ranges in each camera.
        offsets, ids = [], []
        columns, rows = (19 - 1) // tile[0] + 1, (21 - 1) // tile[1] + 1
        limits = (min(n, 17), 0, min(n, 129), n)
        for camera in range(b):
            for tile_index in range(columns * rows):
                count = limits[tile_index % len(limits)]
                offsets.append(len(ids))
                ids.extend(range(camera*n, camera*n+count))
        offsets = torch.tensor(offsets, device=device, dtype=torch.int32).reshape(b, rows, columns)
        ids = torch.tensor(ids, device=device, dtype=torch.int32)
        inputs = xy, conic, opacity, color, z, plane, normal, bg
        if b == 1:
            inputs = tuple(t[0] for t in inputs)
            K, offsets = K[0], offsets[0]
        return inputs, K, offsets, ids

    def render(self, b, scene, flags, implementation, *, sparse=False, half=False, candidate=False,
               tile=(16, 16), forward_strips=1):
        inputs, K, offsets, ids = scene
        inputs = tuple(t.clone().requires_grad_() for t in inputs)
        xy = inputs[0]
        xy.lite_absgrad = True
        xy.compute_position_moments = not candidate
        if candidate:
            xy.auxiliary_absgrad_candidates = torch.arange(xy.shape[-2], device=xy.device) % 2 == 0
        api = single if b == 1 else multi
        out = api.rasterize(*inputs, K, offsets, ids, (19, 21), flags,
                            backward_impl=implementation, bucket_half2=half, bucket_half_cache=half, tile_size=tile,
                            bucket_forward_strips=forward_strips,
                            compute_max_transmittance=not candidate, compute_blend_weight=not candidate)
        images = [out.render] if sparse else [t for t in out[:-1] if t is not None]
        if sparse and out.exp_depth is not None:
            images.append(out.exp_depth)
        torch.manual_seed(1)
        grads = torch.autograd.grad(images, inputs, [torch.randn_like(t)*.01 for t in images], allow_unused=True)
        stats = (xy.absgrad,) if candidate else (xy.absgrad, xy.position_moments, xy.max_transmittance, xy.blend_weight)
        return out, grads, stats

    def test_non_hard_maps_and_statistics(self):
        maps = Mode.ALPHA | Mode.INVERSE | Mode.EXPECTED | Mode.MEDIAN | Mode.NORMAL | Mode.HIT
        for b in (1, 4):
            for channels, flags, sparse in ((3, maps | Mode.RADE, False),
                                             (3, maps, True),
                                             (9, Mode.ALPHA | Mode.NORMAL | Mode.RAW_NORMAL, False),
                                             (0, maps, False),
                                             (3, Mode.ALPHA | Mode.HIT, False)):
                with self.subTest(b=b, channels=channels, flags=flags):
                    scene = self.scene(b, channels)
                    reference = self.render(b, scene, flags, "chunk", sparse=sparse)
                    result = self.render(b, scene, flags, "bucket", sparse=sparse)
                    for ref, actual in zip(reference, result):
                        for a, c in zip(ref, actual):
                            if a is not None:
                                torch.testing.assert_close(a, c, rtol=4e-4, atol=2e-5)

    def test_rectangular_bucket_checkpoints(self):
        flags = Mode.ALPHA | Mode.INVERSE | Mode.HARD | Mode.NORMAL | Mode.RADE
        cases = [((16, 8), b, channels, outputs) for b in (1, 4)
                 for channels, outputs in ((3, Mode.ALPHA), (3, flags), (9, flags))]
        cases += [(tile, 1, 3, outputs) for tile in ((8, 16), (8, 8)) for outputs in (Mode.ALPHA, flags)]
        for tile, b, channels, outputs in cases:
            with self.subTest(tile=tile, batch=b, channels=channels, outputs=outputs):
                # Unaligned tile starts and long lists span multiple checkpoints.
                scene = self.scene(b, channels, 257, tile)
                reference = self.render(b, scene, outputs, "chunk", tile=tile)
                actual = self.render(b, scene, outputs, "bucket", tile=tile)
                for ref, result in zip(reference, actual):
                    for expected, observed in zip(ref, result):
                        if expected is not None:
                            torch.testing.assert_close(expected, observed, rtol=5e-4, atol=5e-5)

    def test_four_strips_match_standard_bucket(self):
        maps = Mode.ALPHA | Mode.HIT | Mode.HARD | Mode.EXPECTED | Mode.NORMAL | Mode.RADE
        for b, channels, flags, half in ((1, 3, Mode.ALPHA | Mode.HIT, True),
                                         (4, 3, Mode.ALPHA, False),
                                         (4, 3, maps, False),
                                         (1, 9, maps, False)):
            with self.subTest(batch=b, channels=channels, flags=flags, half=half):
                scene = self.scene(b, channels, 257)
                (ref_images, *ref_grads) = self.render(b, scene, flags, "bucket", half=half)
                (images, *grads) = self.render(b, scene, flags, "bucket", half=half, forward_strips=4)
                for expected, actual in zip(ref_images, images):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for refs, actuals in zip(ref_grads, grads):
                    for expected, actual in zip(refs, actuals):
                        if expected is not None:
                            torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-5)
        with self.assertRaisesRegex(ValueError, "require a 16x16 tile"):
            tile = (16, 8)
            self.render(1, self.scene(1, 3, tile=tile), Mode(0), "bucket", tile=tile, forward_strips=4)

    def test_half_and_candidate(self):
        for b in (1, 4):
            scene = self.scene(b, 3)
            flags = Mode.ALPHA | Mode.HIT
            ref = self.render(b, scene, flags, "chunk", candidate=True, sparse=True)
            actual = self.render(b, scene, flags, "bucket", candidate=True, sparse=True)
            torch.testing.assert_close(ref[2][0], actual[2][0], rtol=4e-4, atol=2e-5)
            full = self.render(b, scene, flags, "chunk")
            half = self.render(b, scene, flags, "bucket", half=True)
            for a, c in zip(full[0][:-1], half[0][:-1]):
                if a is not None:
                    torch.testing.assert_close(a, c, rtol=.02, atol=.004)
            for group in half[1:]:
                for t in group:
                    if t is not None:
                        self.assertTrue(torch.isfinite(t).all())
            self.assertLessEqual(half[2][-2].amax().item(), 1.0)

    def test_empty_and_hard_maps(self):
        for b in (1, 4):
            for n, flags in ((0, Mode.ALPHA | Mode.HIT), (13, Mode.HARD | Mode.HARD_DEPTH | Mode.HARD_ALPHA)):
                scene = self.scene(b, 3, n)
                ref = self.render(b, scene, flags, "chunk")
                result = self.render(b, scene, flags, "bucket")
                for reference, actual in zip(ref, result):
                    for a, c in zip(reference, actual):
                        if a is not None:
                            torch.testing.assert_close(a, c, rtol=4e-4, atol=2e-5)

    def test_native_hard_alpha_uses_its_own_cap(self):
        inputs, intrinsics, offsets, ids = self.scene(1, 0, 1)
        xy, conic, opacity, color, z, plane, normal, bg = inputs
        xy.fill_(.5)
        opacity.fill_(1.)
        out = single.rasterize(
            xy, conic, opacity, color, z, plane, normal, bg,
            intrinsics, offsets[:1, :1], ids[:1], (1, 1), Mode.ALPHA | Mode.HARD_ALPHA,
            backward_impl="bucket", bucket_alpha_cap=.99,
        )
        torch.testing.assert_close(out.alpha, torch.full_like(out.alpha, .99))
        torch.testing.assert_close(out.hard_alpha, torch.full_like(out.hard_alpha, .999))

    def test_hard_depth_only_crosses_checkpoints(self):
        # Ordinary alpha is below threshold for every splat. The hard chain
        # still has contributors in each of the four buckets.
        n = 97
        device = "cuda"
        xy = torch.tensor([[3.5, 1.5]], device=device).repeat(n, 1).requires_grad_()
        conics = torch.tensor([[1., 0., 1.]], device=device).repeat(n, 1).requires_grad_()
        opacity = torch.full((n,), .1, device=device, requires_grad=True)
        depth = torch.linspace(1., 3., n, device=device, requires_grad=True)
        intrinsics = torch.eye(3, device=device)
        offsets = torch.zeros((1, 1), device=device, dtype=torch.int32)
        ids = torch.arange(n, device=device, dtype=torch.int32)
        results = []
        for impl in ("chunk", "bucket"):
            out = single.rasterize(
                xy, conics, opacity, None, depth, None, None, None,
                intrinsics, offsets, ids, (1, 1), Mode.HARD_DEPTH,
                backward_impl=impl, bucket_size=32,
            )
            grads = torch.autograd.grad(out.hard_depth.sum(), (xy, conics, opacity, depth))
            self.assertTrue(torch.all(grads[-1] > 0))
            results.append((out.hard_depth, *grads))
        for ref, actual in zip(*results):
            torch.testing.assert_close(actual, ref, rtol=4e-4, atol=2e-5)

    def test_wide_features_repeated_backward(self):
        scene = self.scene(1,513,129)
        inputs,K,offsets,ids = scene
        flags = Mode.EXPECTED | Mode.NORMAL | Mode.RAW_NORMAL
        def run(implementation):
            tensors=tuple(t.clone().requires_grad_() for t in inputs)
            out=single.rasterize(*tensors,K,offsets,ids,(19,21),flags,backward_impl=implementation,flat_gradients=True)
            images=(out.render,out.exp_depth,out.normal)
            results=[]
            for seed in (51,52):
                torch.manual_seed(seed)
                results.append(torch.autograd.grad(images,tensors,[torch.randn_like(t)*.001 for t in images],
                                                   retain_graph=True,allow_unused=True))
            return results
        for ref,actual in zip(run("chunk"),run("bucket")):
            for a,c in zip(ref,actual):
                if a is not None:
                    torch.testing.assert_close(a,c,rtol=4e-4,atol=2e-5)
