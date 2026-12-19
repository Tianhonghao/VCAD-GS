"""Synthetic CPU tests. No dataset, rasterizer or benchmark scores required."""
import unittest
import torch
from inference import predict, residual_stats
from networks import RefinementUNet
from utils.loss_utils import range_penalty, ssim


class Method(unittest.TestCase):
    def test_channels(self):
        from utils.general_utils import split_camera_channels
        rgba = torch.rand(4, 11, 17)
        rgb, alpha = split_camera_channels(rgba)
        torch.testing.assert_close(rgb, rgba[:3])
        torch.testing.assert_close(alpha, rgba[3:])
        self.assertIsNone(split_camera_channels(torch.rand(3,4,11))[1])

    def test_reference_reload(self):
        import tempfile
        from types import SimpleNamespace
        from inference import save_state, state_path, restore_state
        from networks import AppearanceMLP
        torch.manual_seed(5)
        with tempfile.TemporaryDirectory() as root:
            state_path(root, 20).parent.mkdir(parents=True)
            g = SimpleNamespace(active_sh_degree=0, decode_rgb=False, use_neural_appearance=True,
                                get_xyz=torch.zeros(3,3), appearance_mlp=AppearanceMLP(input_dim=36),
                                get_appearance_embedding=lambda:torch.zeros(3,32))
            scene = SimpleNamespace(gaussians=g,model_path=root)
            net = RefinementUNet()
            x = torch.rand(3,41,51)
            net(x[None])
            expected = predict(net,x)
            save_state(scene,20,net)
            g.active_sh_degree = 3
            loaded = restore_state(scene,root,20)
            self.assertEqual(g.active_sh_degree,0)
            self.assertFalse(loaded.training)
            torch.testing.assert_close(expected,predict(loaded,x))
            g.get_xyz = torch.zeros(4,3)
            with self.assertRaises(ValueError):
                restore_state(scene,root,20)

    def test_gradient(self):
        x = torch.tensor([3., 2., 1., 4., 5., .5], requires_grad=True)
        v = torch.tensor([True]*5+[False])
        loss = range_penalty(x, v, 5., 20000, .05)
        self.assertAlmostEqual(loss.item(), .05)
        loss.backward()
        torch.testing.assert_close(x.grad, torch.tensor([0.,0.,-1.,1.,0.,0.]) * (.05/3))
        self.assertEqual(range_penalty(x, v, 4., 20000, .05).item(), 0.)

    def test_sampling(self):
        torch.manual_seed(3)
        x = torch.linspace(.1,4.9,20100,requires_grad=True)
        loss = range_penalty(x, x>0, 5., 20000, .05)
        loss.backward()
        nonzero = x.grad[x.grad!=0]
        torch.testing.assert_close(nonzero, torch.tensor([-1.,1.])*(.05/19999),atol=1e-10,rtol=1e-5)

    def test_bounds(self):
        x,y = torch.tensor([1.2]),torch.tensor([.95])
        row = residual_stats(x,torch.ones_like(x),y)
        self.assertEqual(row["B_tau"],0.)
        self.assertAlmostEqual(row["B_interval"],.0025)
        with self.assertRaises(ValueError):
            residual_stats(x,y,y)
        with self.assertRaises(ValueError):
            residual_stats(x,x*float("nan"),y)

    def test_network(self):
        torch.manual_seed(9)
        net = RefinementUNet()
        for h,w in [(40,48),(41,51),(40,51),(41,48)]:
            raw = torch.rand(3,h,w)*1.5-.25
            gt = torch.rand_like(raw)
            with torch.no_grad():
                out = predict(net,raw)
                self.assertTrue(net.training)
                row = residual_stats(raw,out,gt)
                self.assertLessEqual(row["B_tau"],row["B_interval"]+1e-6)
                self.assertLessEqual(row["B_interval"],row["refined_mse"]+1e-6)
                self.assertAlmostEqual(ssim(gt,gt).item(),1.,places=5)

    def test_backward(self):
        torch.manual_seed(11)
        net = RefinementUNet()
        x = torch.rand(1,3,32,33,requires_grad=True)
        out = net(x)
        gt = torch.rand_like(x)
        loss = .8*(out-gt).abs().mean()+.2*(1-ssim(out,gt))
        loss.backward()
        for p in (x,net.final.weight,net.enc1[0].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(),0)

