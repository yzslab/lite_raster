"""The single-view API is the independent per-camera reference for batch addressing and reductions."""

import unittest
from types import SimpleNamespace

import torch

import lite_raster as single
from lite_raster import Mode, multi
from lite_raster.loss import fused_l1_ssim, fused_tile_l1_ssim


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class MultiCamera(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(651)
        self.size = 29, 19
        self.b, self.n = 3, 13
        self.view = torch.eye(4, device="cuda").repeat(self.b, 1, 1)
        self.view[:, 0, 3] = torch.tensor([0.0, -0.27, 200.0], device="cuda")
        self.K = torch.tensor([[25.0, 0.0, 14.0], [0.0, 23.0, 9.0], [0.0, 0.0, 1.0]], device="cuda").repeat(
            self.b, 1, 1
        )
        self.K[:, 0, 0] += torch.arange(self.b, device="cuda") * 5
        self.center = -self.view[:, :3, 3].contiguous()
        self.means = torch.randn(self.n, 3, device="cuda") * 0.3
        self.means[:, 2] += 2.0
        self.scales = torch.rand_like(self.means) * 0.12 + 0.06
        self.quats = torch.nn.functional.normalize(torch.randn(self.n, 4, device="cuda"))
        self.alpha = torch.rand(self.b, self.n, device="cuda") * 0.4 + 0.4
        self.sh = torch.randn(self.n, 16, 3, device="cuda") * 0.1
        self.bg = torch.rand(self.b, 3, device="cuda")

    def pre(self, idx=None):
        s = slice(None) if idx is None else slice(idx, idx + 1)
        return self.view[s], self.K[s], self.size, self.center[s]

    def close(self, a, b):
        torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)

    def test_projection_and_lists(self):
        for b, n in ((1, self.n), (3, self.n), (3, 0)):
            for kind, encoder in (("precise", multi.isect_encode_precise), ("bbox", multi.isect_encode)):
                pre = self.view[:b], self.K[:b], self.size, self.center[:b]
                geom = self.means[:n], self.scales[:n], self.quats[:n]
                alpha = self.alpha[:b, :n]
                for legacy in (True, False):
                    kw = dict(
                        planes=not legacy, normals=not legacy, legacy=legacy, compensate=True, chained_isect=kind
                    )
                    full, planes, norm, chains = multi.project(pre, *geom, isect_opacities=alpha, **kw)
                    lists = encoder(pre, full, alpha * full[7])
                    for x, y in zip(lists, chains):
                        self.assertTrue(torch.equal(x, y))
                    total = 0
                    for c in range(b):
                        ref, p, v, (counts, keys, ids, offsets) = single.project(
                            self.pre(c), *geom, isect_opacities=alpha[c], **kw
                        )
                        mask = ref[0][0] > 0
                        for x, y in zip(full, ref):
                            if y is not None:
                                self.close(x[c, mask], y[0, mask])
                        if p is not None:
                            self.close(planes[c], p)
                            self.close(norm[c], v)
                        self.assertTrue(torch.equal(chains[0][c], counts[0]))
                        self.assertTrue(
                            torch.equal(chains[1][total : total + len(keys)], keys + ((c * offsets.numel()) << 32))
                        )
                        self.assertTrue(torch.equal(chains[2][total : total + len(ids)], ids + c * n))
                        self.assertTrue(torch.equal(chains[3][c], offsets[0] + total))
                        total += len(ids)
                    self.assertEqual(total, chains[2].numel())

    def test_sort_perturbation_with_signed_depths(self):
        device = self.means.device
        means = torch.tensor([[.4, 0., 2.], [-3., 0., 2.1], [0., 0., -1.]], device=device, requires_grad=True)
        scales = torch.full_like(means, .8, requires_grad=True)
        quats = torch.tensor([[1., 0., 0., 0.]] * len(means), device=device)
        alpha = torch.tensor([.85, .8, .8], device=device)
        rgb = torch.eye(3, device=device)
        K = torch.tensor([[6., 0., 16.], [0., 6., 16.], [0., 0., 1.]], device=device)

        for b in (1, 4):
            api = single if b == 1 else multi
            pre = torch.eye(4, device=device).repeat(b, 1, 1), K.repeat(b, 1, 1), (32, 32), means.new_zeros((b, 3))
            zero = means.new_zeros((b, 2))
            direction = zero.clone()
            direction[0, 0] = 1.  # The second gaussian's sort depth becomes negative.

            def render(kind, direction, *, chained=True, backward="chunk"):
                keys = None if direction is None else torch.empty((b, len(means)), dtype=torch.int32, device=device)
                options = dict(planes=True, sort_direction=direction, sort_keys=keys)
                precise = kind == "precise"
                if chained:
                    options.update(chained_isect=kind, isect_opacities=alpha if precise else None)
                full, planes, _, *extra = api.project(pre, means, scales, quats, **options)
                radii, xy, z, conic = full[:4]
                encoder = api.isect_encode_precise if precise else api.isect_encode
                lists = extra[0] if chained else encoder(pre, full, alpha, sort_keys=keys)
                if b == 1:
                    xy, z, conic = xy[0], z[0], conic[0]
                result = api.rasterize(xy, conic, alpha, rgb, z, planes, None, None, K, lists[3], lists[2], pre[2],
                                       Mode.EXPECTED | Mode.RADE, backward_impl=backward)
                images = result.render, result.exp_depth
                grads = torch.autograd.grad(sum(image.square().mean() for image in images), (means, scales))
                return lists, z.reshape(b, -1)[radii > 0], images, grads

            for kind in ("bbox", "precise"):
                with self.subTest(b=b, kind=kind):
                    base, base_z, base_images, base_grads = render(kind, None)
                    flat, _, flat_images, flat_grads = render(kind, zero)
                    shifted, shifted_z, images, grads = render(kind, direction)
                    separate, _, separate_images, warp_grads = render(kind, direction, chained=False, backward="warp")
                    for i in (0, 2, 3):
                        self.assertTrue(torch.equal(base[i], flat[i]))
                    for lhs, rhs in zip(base_images, flat_images):
                        self.assertTrue(torch.equal(lhs, rhs))
                    self.assertTrue(torch.equal(base_z, shifted_z))
                    self.assertTrue(torch.equal(base[1] >> 32, shifted[1] >> 32))
                    self.assertTrue(torch.equal(base[0], shifted[0]))
                    self.assertTrue(torch.equal(base[3], shifted[3]))
                    self.assertFalse(torch.equal(base[2], shifted[2]))
                    neg_keys = shifted[1][shifted[2] == 1] & 0xffffffff
                    self.assertTrue(neg_keys.numel() and (neg_keys < 0x80000000).all())
                    self.assertGreater((base_images[0] - images[0]).abs().max().item(), .01)
                    if b > 1:
                        for lhs, rhs in zip(base_images, images):
                            self.assertTrue(torch.equal(lhs[1:], rhs[1:]))
                    for lhs, rhs in zip(shifted + images, separate + separate_images):
                        self.assertTrue(torch.equal(lhs, rhs))
                    for lhs, rhs in (*zip(base_grads, flat_grads), *zip(grads, warp_grads)):
                        self.close(lhs, rhs)

    def render(self, api, idx, mode, flags, stats):
        batch = idx is None
        pre = self.pre(idx)
        opacity = self.alpha if batch else self.alpha[idx]
        full, planes, norm, (_, _, ids, offsets) = api.project(
            pre,
            self.means,
            self.scales,
            self.quats,
            planes=True,
            normals=True,
            compensate=True,
            isect_opacities=opacity,
        )
        radii, xy, z, conic, dirs = full[:5]
        xy_state = xy.position_moment_state
        comp = full[7]
        if not batch:
            radii, xy, z, conic, dirs, comp = (t[0] for t in (radii, xy, z, conic, dirs, comp))
            xy.position_moment_state = xy_state
        xy.lite_absgrad = True
        xy.compute_position_moments = stats
        color = api.sh_color(2, dirs, self.sh, visible=radii > 0)
        bg = self.bg if batch else self.bg[idx]
        out = api.rasterize(
            xy,
            conic,
            opacity * comp,
            color,
            z,
            planes,
            norm,
            bg,
            self.K if batch else self.K[idx],
            offsets,
            ids,
            self.size,
            flags,
            backward_impl=mode,
            compute_max_transmittance=stats and mode == "chunk",
            compute_blend_weight=stats and mode == "chunk",
        )
        return out, xy, xy_state

    def test_outputs_gradients_and_statistics(self):
        params = self.means, self.scales, self.quats, self.alpha, self.sh, self.bg, self.view
        for p in params:
            p.requires_grad_()
        for mode in ("pixel", "warp", "chunk"):
            for raw in (False, True):
                flags = Mode(1023) | (Mode.RAW_NORMAL if raw else Mode(0))
                # RAW_NORMAL is also exercised without RaDe to use center Z.
                if raw:
                    flags &= ~Mode.RADE
                out, xy, state = self.render(multi, None, mode, flags, True)
                up = [torch.randn_like(t) * 0.001 for t in out[:-1]]
                grads = torch.autograd.grad(out[:-1], params, up)
                refs = [self.render(single, i, mode, flags, True) for i in range(self.b)]
                for i, (view, _, _) in enumerate(refs):
                    for t, r in zip(out, view):
                        self.assertTrue(torch.equal(t[i], r))
                ref = torch.autograd.grad(
                    [v for row, _, _ in refs for v in row[:-1]], params, [g[i] for i in range(self.b) for g in up]
                )
                for a, b in zip(grads, ref):
                    self.close(a, b)
                for i, (_, points, stats) in enumerate(refs):
                    self.close(xy.absgrad[i], points.absgrad)
                    self.close(state["pixel"][i], stats["pixel"])
                    self.close(state["world"][i], stats["world"][0])
                    if mode == "chunk":
                        self.close(xy.max_transmittance[i], points.max_transmittance)
                        self.close(xy.blend_weight[i], points.blend_weight)

    def test_losses_and_depth_normals(self):
        x = torch.rand(3, 3, 19, 29, device="cuda", requires_grad=True)
        y = torch.rand_like(x)
        for op in (fused_l1_ssim, fused_tile_l1_ssim):
            for mode in ("l1", "l2", "l1+l2"):
                kw = dict(return_pixel_errors=True, rgb_diff_loss=mode)
                out = op(x, y, **kw)
                views = list(zip(*(op(a, b, **kw) for a, b in zip(x, y))))
                ref = [torch.stack(v).mean() for v in views[:3]] + [torch.stack(views[3])]
                for a, b in zip(out, ref):
                    self.close(a, b)
                g = [torch.randn_like(t) for t in out]
                self.close(torch.autograd.grad(out, x, g)[0], torch.autograd.grad(ref, x, g)[0])
        depth = x[:, 0]
        norms = multi.depth_to_normal(depth, self.K)
        ref = torch.stack([single.depth_to_normal(d, k) for d, k in zip(depth, self.K)])
        self.assertTrue(torch.equal(norms, ref))
        g = torch.randn_like(norms)
        self.close(torch.autograd.grad(norms, x, g)[0], torch.autograd.grad(ref, x, g)[0])

    def test_fused_adam_reduces_before_updating(self):
        from lite_raster.fused_adam import BackwardAdam

        ids = torch.arange(0, self.n, 2, device="cuda")
        raw = [
            self.means,
            self.scales.log(),
            self.quats,
            self.alpha[:1].T.contiguous(),
            self.sh[:, :1],
            self.sh[:, 1:],
        ]
        names = BackwardAdam.geometry + BackwardAdam.colors

        def run(fused):
            prim = [t.detach().clone().contiguous().requires_grad_() for t in raw]
            moments = {
                p: {"exp_avg": torch.full_like(p, 0.02), "exp_avg_sq": torch.full_like(p, 0.01)} for p in prim
            }
            groups = [
                dict(params=[p], name=n, lr=0.001, betas=(0.87, 0.99), eps=1e-8) for p, n in zip(prim, names)
            ]
            adam = (
                BackwardAdam([SimpleNamespace(param_groups=groups, row_state=moments.__getitem__)], {})
                if fused
                else None
            )
            if fused:
                full, plane, norm, opacity, scale, lists = multi.project_adam(
                    self.pre(),
                    ids,
                    *prim[:4],
                    adam,
                    eps=0.3,
                    radius_clip=0.0,
                    compensate=True,
                    planes=True,
                    normals=True,
                    chained_isect="precise",
                )
                for a, b in zip(lists, multi.isect_encode_precise(self.pre(), full, opacity)):
                    self.assertTrue(torch.equal(a, b))
            else:
                pos, scale, rot, alpha = multi.compact_geometry(ids, *prim[:4])
                full, plane, norm = multi.project(
                    self.pre(), pos, scale, rot, compensate=True, planes=True, normals=True
                )
                opacity = alpha[:, 0] * full[7]
            rgb = multi.indexed_sh_color(ids, full[4], full[0] > 0, *prim[4:], 2, adam=adam)
            loss = opacity.square().sum() + rgb.square().sum() + scale.sum() + plane.sum() + norm.sum()
            for t in (full[1], full[3]):
                loss = loss + t[full[0] > 0].sum()
            loss.backward()
            if fused:
                adam.apply_pending_adam()
                adam.apply_pending_adam()
            else:
                for p in prim:
                    m = moments[p]
                    multi.update_rows(
                        p,
                        p.grad.coalesce().values(),
                        m["exp_avg"],
                        m["exp_avg_sq"],
                        ids,
                        0.001,
                        (0.87, 0.99),
                        1e-8,
                        dense_grad=False,
                    )
            return [t for p in prim for t in (p, *moments[p].values())]

        for a, b in zip(run(False), run(True)):
            self.close(a, b)

    def test_shared_features_and_background(self):
        opacity = self.alpha[0].requires_grad_()
        for channels, mode in ((0, "chunk"), (5, "warp"), (513, "chunk")):
            features = self.means.new_empty((self.n, channels)).uniform_().requires_grad_()
            bg = self.means.new_empty(channels).uniform_().requires_grad_()

            def render(idx):
                api = multi if idx is None else single
                pre = self.pre(idx)
                full, _, _, (_, _, ids, offsets) = api.project(
                    pre, self.means, self.scales, self.quats, chained_isect="bbox"
                )
                xy, z, conic = full[1:4]
                if idx is not None:
                    xy, z, conic = xy[0], z[0], conic[0]
                return api.rasterize(
                    xy,
                    conic,
                    opacity,
                    features,
                    z,
                    None,
                    None,
                    bg,
                    self.K[0],
                    offsets,
                    ids,
                    self.size,
                    Mode.EXPECTED,
                    backward_impl=mode,
                )

            result = render(None)
            refs = [render(c) for c in range(self.b)]
            self.assertTrue(torch.equal(result.exp_depth, torch.stack([r.exp_depth for r in refs])))
            output, ref = result.exp_depth, torch.stack([r.exp_depth for r in refs])
            params = (opacity,)
            if channels:
                output, ref = result.render, torch.stack([r.render for r in refs])
                self.assertTrue(torch.equal(output, ref))
                params = (opacity, features, bg)
            else:
                self.assertIsNone(result.render)
            weights = torch.randn_like(output) * 0.001
            for g, expected in zip(
                torch.autograd.grad(output, params, weights), torch.autograd.grad(ref, params, weights)
            ):
                self.close(g, expected)

    def test_candidate_absgrad(self):
        self.means.requires_grad_()
        masks = torch.rand(self.b, self.n, device="cuda") > 0.5
        for mask in (masks[0], masks):
            out, xy, _ = self.render(multi, None, "chunk", Mode.ALPHA, False)
            xy.auxiliary_absgrad_candidates = mask
            up = torch.randn_like(out.render)
            out.render.backward(up)
            for c in range(self.b):
                ref, points, _ = self.render(single, c, "chunk", Mode.ALPHA, False)
                selected = mask[c] if mask.ndim == 2 else mask
                points.auxiliary_absgrad_candidates = selected
                ref.render.backward(up[c])
                self.close(xy.absgrad[c], points.absgrad)
                self.assertEqual(xy.absgrad[c, ~selected].count_nonzero().item(), 0)

    def test_sh_coefficients(self):
        dirs = torch.randn(self.b, self.n, 3, device="cuda")
        visible = torch.rand(self.b, self.n, device="cuda") > 0.3
        coeffs = torch.randn(self.n, 25, 3, device="cuda", requires_grad=True)
        weights = torch.randn_like(dirs)
        for degree in range(5):
            ref = torch.stack([single.sh_color(degree, d, coeffs, visible=v) for d, v in zip(dirs, visible)])
            (grad,) = torch.autograd.grad(ref, coeffs, weights)
            for arguments in ((coeffs,), (coeffs[:, :1], coeffs[:, 1:])):
                rgb = multi.sh_color(degree, dirs, *arguments, visible=visible)
                self.assertTrue(torch.equal(rgb, ref))
                self.close(torch.autograd.grad(rgb, coeffs, weights)[0], grad)

    def test_cluster_union_and_model_row_statistics(self):
        # Each camera sees a different physical cluster. The last cluster is hidden from all.
        self.view[:, 0, 3] = torch.tensor([0.0, -40.0, -80.0], device="cuda")
        count = 4 * 128
        order = torch.arange(count, device="cuda")
        clusters = (order // 128).int()
        means = torch.zeros(count, 3, device="cuda")
        means[:, 0] = clusters * 40
        means[:, 2] = 2.0
        scales = torch.full_like(means, 0.1)
        log_scales = scales.log()
        bounds = multi.ClusterBounds(means, log_scales)

        def rows(pre):
            return multi.visible_rows(pre, means, scales, order, clusters, 128, 0.3)

        refs = [rows(self.pre(c)) for c in range(self.b)]
        wanted = torch.unique(torch.cat(refs))
        self.assertEqual(len(wanted), 3 * 128)
        self.assertTrue(torch.equal(rows(self.pre()), wanted))
        self.assertTrue(torch.equal(bounds.visible_rows(self.pre(), means, log_scales, 0.3), wanted))

        model_ids = torch.arange(self.n, device="cuda") * 2
        tiles = torch.randint(0, 3, (self.b, self.n), dtype=torch.int32, device="cuda")
        radii = torch.randint_like(tiles, 1, 10)
        grad = torch.randn(self.b, self.n, 2, device="cuda")
        scale = torch.rand(self.b, 2, device="cuda")
        for ids in (None, model_ids):
            length = self.n if ids is None else 2 * self.n
            batched = [torch.rand(length, device="cuda") for _ in range(3)]
            expected = [a.clone() for a in batched]
            self.assertTrue(multi.try_update_density_stats(ids, tiles, radii, grad, scale, *batched))
            for c in range(self.b):
                self.assertTrue(
                    multi.try_update_density_stats(ids, tiles[c], radii[c], grad[c], scale[c], *expected)
                )
            for actual, ref in zip(batched, expected):
                self.close(actual, ref)

    def test_removal_scores(self):
        colors = torch.rand(self.n, 3, device="cuda")
        model_ids = torch.arange(self.n, device="cuda") * 2
        for rows in (None, model_ids):
            length = self.n if rows is None else 2 * self.n
            actual = torch.zeros(length, device="cuda")
            expected = torch.zeros_like(actual)
            for c in (None, *range(self.b)):
                api = multi if c is None else single
                pre = self.pre(c)
                full, _, _, (_, _, ids, offsets) = api.project(
                    pre, self.means, self.scales, self.quats, chained_isect="bbox"
                )
                xy, conic = full[1], full[3]
                alpha, K, bg = self.alpha, self.K, self.bg
                if c is not None:
                    xy, conic, alpha, K, bg = xy[0], conic[0], alpha[c], K[c], bg[c]
                result = api.rasterize(
                    xy, conic, alpha, colors, None, None, None, bg, K, offsets, ids, self.size, Mode(0)
                )
                multi.accumulate_rgb_removal(
                    xy,
                    conic,
                    alpha,
                    colors,
                    offsets,
                    ids,
                    result.render,
                    rows,
                    actual if c is None else expected,
                    self.size,
                    phase=5,
                )
            self.assertGreater(expected.sum().item(), 0)
            self.close(actual, expected)

    def test_warp_rgb_with_fixed_per_camera_backgrounds(self):
        self.means.requires_grad_()
        self.alpha.requires_grad_()
        self.sh.requires_grad_()
        upstream = torch.randn(self.b, 3, *reversed(self.size), device="cuda") * 0.001
        for absolute in (False, True):
            results = []
            for mode in ("pixel", "warp"):
                out, xy, _ = self.render(multi, None, mode, Mode.HIT, False)
                xy.lite_absgrad = absolute
                grads = torch.autograd.grad(out.render, (xy, self.alpha, self.sh), upstream)
                results.append((*grads, xy.absgrad) if absolute else grads)
            for reference, actual in zip(*results):
                self.close(actual, reference)

    def test_four_view_training_loss_with_disjoint_visibility(self):
        self.b = 4
        take = [0, 1, 1, 0]
        self.view = self.view[take]
        self.view[:, 0, 3] = torch.tensor([0.0, 200.0, -20.0, 0.2], device="cuda")
        self.center = -self.view[:, :3, 3].contiguous()
        self.means[self.n // 2 :, 0] += 20.0
        self.K, self.alpha, self.bg = self.K[take], self.alpha[take], self.bg[take]
        params = self.means, self.scales, self.quats, self.alpha, self.sh, self.bg
        for p in params:
            p.requires_grad_()
        targets = torch.rand(self.b, 3, *reversed(self.size), device="cuda")
        for mode in ("warp", "chunk"):
            result, _, _ = self.render(multi, None, mode, Mode.HIT, False)
            self.assertFalse(result.hit[1].any())
            exclusive = result.hit[2] & ~result.hit[0]
            self.assertTrue(exclusive.any())
            loss = multi.fused_l1_ssim(result.render, targets)[0]
            views = [self.render(single, c, mode, Mode.HIT, False)[0].render for c in range(self.b)]
            expected = torch.stack([fused_l1_ssim(x, y)[0] for x, y in zip(views, targets)]).mean()
            self.close(loss, expected)
            grads = torch.autograd.grad(loss, params)
            self.assertGreater(grads[0][exclusive].abs().sum().item(), 0)
            for a, b in zip(grads, torch.autograd.grad(expected, params)):
                self.close(a, b)

    def test_empty_scene_background(self):
        w, h = self.size
        bg = self.bg.requires_grad_()
        full, _, _, (_, _, ids, offsets) = multi.project(
            self.pre(), self.means[:0], self.scales[:0], self.quats[:0], chained_isect="bbox"
        )
        for mode in ("pixel", "warp", "chunk"):
            out = multi.rasterize(
                full[1],
                full[3],
                self.alpha[:, :0],
                self.means[:0],
                None,
                None,
                None,
                bg,
                self.K,
                offsets,
                ids,
                self.size,
                Mode.ALPHA | Mode.HIT,
                backward_impl=mode,
            )
            self.assertTrue(torch.equal(out.render, bg[:, :, None, None].expand(-1, -1, h, w)))
            self.assertEqual(out.hit.shape, (self.b, 0))
            self.assertEqual(out.alpha.count_nonzero().item(), 0)
            self.close(torch.autograd.grad(out.render.sum(), bg)[0], torch.full_like(bg, h * w))
