"""Exact shared binning and fused geometry optimizations."""
import unittest
from types import SimpleNamespace

import torch

from lite_raster import multi
from lite_raster.fused_adam import BackwardAdam


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SharedPaths(unittest.TestCase):
    def test_deferred_sh_direction_without_projection_adjoint(self):
        torch.manual_seed(530)
        n = 97
        means = torch.randn(n, 3, device="cuda") * .2
        means[:, 2] += 3.
        means[32:64, 0] += 20.
        scales = torch.full_like(means, -.9)
        quat = torch.randn(n, 4, device="cuda")
        opacity = torch.zeros(n, 1, device="cuda")
        dc = torch.rand(n, 1, 3, device="cuda")
        rest = (torch.randn(n, 15, 3, device="cuda") * .03).bfloat16()
        ids = torch.arange(n, device="cuda")
        for b in (1, 4):
            view = torch.eye(4, device="cuda").repeat(b, 1, 1)
            K = torch.tensor([[55., 0., 30.], [0., 57., 20.], [0., 0., 1.]], device="cuda").repeat(b, 1, 1)
            pre = view, K, (59, 41), -view[:, :3, 3].contiguous()

            def run(explicit_zero, offset_rest=False, row_rmsprop=False):
                params = [t.detach().clone().requires_grad_() for t in (means, scales, quat, opacity, dc, rest)]
                if offset_rest:
                    # BF16 storage with four-byte alignment cannot use the
                    # eight-byte vector update, even though it is contiguous.
                    storage = rest.new_empty(rest.numel()+2)
                    params[-1] = storage[2:].view_as(rest).copy_(rest).requires_grad_()
                moments = {p: dict(exp_avg=torch.full_like(p, .02), exp_avg_sq=torch.full_like(p, .01)) for p in params}
                if row_rmsprop:
                    moments[params[-1]] = dict(exp_avg=rest.new_empty((n, 0, 3)),
                                               exp_avg_sq=means.new_full((n, 1, 1), .01))
                groups = [dict(params=[p], name=name, lr=.001, betas=(.87, .99), eps=1e-8)
                          for p, name in zip(params, BackwardAdam.geometry + BackwardAdam.colors)]
                adam = BackwardAdam([SimpleNamespace(param_groups=groups, row_state=moments.__getitem__)], {},
                                    fused_gather=True, recompute_geometry=True, sh_direction_grad=True,
                                    selective_adam=True)
                full, _, _, _, _ = multi.project_adam(pre, ids, *params[:4], adam, eps=.3, radius_clip=0.)
                rgb = multi.indexed_sh_color(ids, full[4], full[0] > 0, *params[4:], 3, adam=adam)
                loss = rgb.square().sum()
                if explicit_zero:
                    loss = loss + full[4].sum() * 0.
                loss.backward()
                self.assertIsNotNone(adam._pending_geometry)
                adam.apply_pending_adam()
                self.assertFalse(torch.equal(params[0], means))
                return tuple(t for p in params for t in (p, *moments[p].values()))

            for implicit, explicit, offset in zip(run(False), run(True), run(False, offset_rest=True)):
                torch.testing.assert_close(implicit, explicit, rtol=0., atol=0.)
                torch.testing.assert_close(implicit, offset, rtol=0., atol=0.)
            for aligned, offset in zip(run(False, row_rmsprop=True), run(False, offset_rest=True, row_rmsprop=True)):
                torch.testing.assert_close(aligned, offset, rtol=0., atol=0.)

    def test_opacity_aware_projection_radius(self):
        means = torch.tensor([[0.,0.,3.],[0.,0.,3.]],device="cuda")
        scales = torch.tensor([[.1,.2,.1],[.1,.2,.1]],device="cuda")
        quats = torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]],device="cuda")
        logits = torch.tensor([[-10.],[0.]],device="cuda")
        ids = torch.arange(2,device="cuda")
        for b in (1,4):
            view = torch.eye(4,device="cuda").repeat(b,1,1)
            K = torch.tensor([[55.,0.,30.],[0.,57.,20.],[0.,0.,1.]],device="cuda").repeat(b,1,1)
            pre = view,K,(59,41),view.new_zeros((b,3))
            # Ordinary evaluation uses the full reference ellipse.
            full,_,_ = multi.project(pre,means,scales,quats,opacity_aware_radius=True)
            self.assertTrue((full[0] > 0).all())
            for compensate in (False,True):
                params = [x.detach().clone().requires_grad_() for x in (means,scales.log(),quats,logits)]
                groups = [dict(params=[p],name=name,lr=.001,betas=(.87,.99),eps=1e-8)
                          for p,name in zip(params,BackwardAdam.geometry)]
                adam = BackwardAdam([SimpleNamespace(param_groups=groups)],{},fused_gather=True,recompute_geometry=True,fuse_tile_count=True)
                result,_,_,alpha,_,lists = multi.project_adam(pre,ids,*params,adam,eps=.3,radius_clip=0.,
                    compensate=compensate,chained_isect="precise",isect_sort="auto",opacity_aware_radius=True)
                self.assertTrue((result[0][:,0] == 0).all())
                ext = (2*(alpha[:,1]*255.).log()).sqrt().clamp_max(3.33)
                expected = torch.ceil(ext*((57.*.2/3)**2+.3)**.5).to(torch.int32)
                torch.testing.assert_close(result[0][:,1],expected,rtol=0.,atol=0.)
                ref = multi.isect_encode_precise(pre,result,alpha,isect_sort="pairs")
                for a,c in zip(lists,ref):
                    self.assertTrue(torch.equal(a,c))

    def test_exact_sort_and_fused_projection(self):
        torch.manual_seed(334)
        n = 173
        means = torch.randn(n, 3, device="cuda") * .4
        means[:, 2] += 3
        scales = (torch.rand_like(means)*.05+.06).log()
        quat = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"))
        opacity = torch.rand(n, 1, device="cuda") + .3
        ids = torch.arange(1,n,2,device="cuda")
        for b in (1,4):
            view = torch.eye(4, device="cuda").repeat(b,1,1)
            view[:,0,3] = torch.linspace(0,.3,b,device="cuda")
            K = torch.tensor([[55.,0.,30.],[0.,57.,20.],[0.,0.,1.]],device="cuda").repeat(b,1,1)
            pre = view,K,(59,41),-view[:,:3,3].contiguous()

            def run(options, sort):
                params = [x.detach().clone().requires_grad_() for x in (means,scales,quat,opacity)]
                moments = {p:dict(exp_avg=torch.full_like(p,.02),exp_avg_sq=torch.full_like(p,.01)) for p in params}
                groups = [dict(params=[p],name=name,lr=.001,betas=(.87,.99),eps=1e-8)
                          for p,name in zip(params,BackwardAdam.geometry)]
                adam = BackwardAdam([SimpleNamespace(param_groups=groups,row_state=moments.__getitem__)],{},**options)
                full,plane,norm,alpha,scale,intersections = multi.project_adam(
                    pre,ids,*params,adam,eps=.3,radius_clip=0.,compensate=True,planes=True,normals=True,
                    chained_isect="precise",isect_sort=sort)
                mask = full[0]>0
                loss = full[1][mask].sum()+full[3][mask].sum()+plane.sum()+norm.sum()+alpha.square().sum()+scale.sum()
                loss.backward()
                adam.apply_pending_adam()
                for implementation in ("pairs","packed","two_stage","auto"):
                    lists = multi.isect_encode_precise(pre,full,alpha,isect_sort=implementation)
                    for a,c in zip(intersections,lists):
                        self.assertTrue(torch.equal(a,c))
                return intersections, tuple(t for p in params for t in (p,*moments[p].values()))

            ref_lists, ref_params = run({},"pairs")
            for sort in ("packed","two_stage"):
                lists,params = run(dict(fused_gather=True,recompute_geometry=True,fuse_tile_count=True),sort)
                for a,c in zip(ref_lists,lists):
                    self.assertTrue(torch.equal(a,c))
                for a,c in zip(ref_params,params):
                    torch.testing.assert_close(a,c,rtol=3e-4,atol=3e-5)

    def test_sort_depth_overflow_and_custom_keys(self):
        device="cuda"
        b,n=4,6
        size=(29,19)
        xy=torch.full((b,n,2),12.,device=device)
        radii=torch.full((b,n),14,dtype=torch.int32,device=device)
        z=torch.tensor([2.,2.,.001,1.e10,1.,1.],device=device).repeat(b,1)
        conic=torch.tensor([.03,0.,.03],device=device).repeat(b,n,1)
        opacity=torch.full((b,n),.6,device=device)
        projection=radii,xy,z,conic
        pre=(None,None,size,None)
        custom=torch.tensor([0x7fffffff,-11,0,0,1,-1],dtype=torch.int32,device=device).repeat(b,1)
        for keys in (None,custom):
            ref=multi.isect_encode_precise(pre,projection,opacity,sort_keys=keys)
            for implementation in ("packed","two_stage","auto"):
                result=multi.isect_encode_precise(pre,projection,opacity,sort_keys=keys,isect_sort=implementation)
                for a,c in zip(ref,result):
                    self.assertTrue(torch.equal(a,c))
