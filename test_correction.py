import unittest
from pathlib import Path
import torch
from correction import TAU, auxiliary
from full_eval import commands
from networks import RefinementUNet

class Routing(unittest.TestCase):
    def test_value(self):
        x,y,d = torch.meshgrid(torch.arange(-5,26,dtype=torch.double)/20,
                               torch.arange(21,dtype=torch.double)/20,
                               torch.arange(-4,5,dtype=torch.double)/40,indexing="ij")
        for a,b,c in zip(x.flatten(),y.flatten(),d.flatten()):
            self.assertAlmostEqual(auxiliary(a,c,b,"preclip").item(),
                                   auxiliary(a,c,b,"routed").item(),places=12)

    def test_direct_gradient(self):
        x=torch.tensor([.1,.46,.52,.9],requires_grad=True)
        y=torch.full_like(x,.5)
        d=torch.tensor([.03,.08,-.06,-.07],requires_grad=True)
        a,b=torch.autograd.grad(4*auxiliary(x,d,y,"preclip"),(x,d))
        u,v=torch.autograd.grad(4*auxiliary(x,d,y,"routed"),(x,d))
        torch.testing.assert_close(a,torch.tensor([-1.,1.,-1.,1.]))
        torch.testing.assert_close(u,torch.tensor([-1.,0.,0.,1.]))
        torch.testing.assert_close(b,v)

    def test_network_gradient(self):
        torch.manual_seed(77)
        x=torch.rand(1,3,32,35,requires_grad=True)
        net=RefinementUNet().eval()
        y=(x.detach()+.04).clamp(0,1)
        out,d=net(x,return_delta=True)
        torch.testing.assert_close(out,net(x))
        self.assertLessEqual(d.abs().max().item(),TAU)
        plain=auxiliary(x,d,y,"preclip")
        routed=auxiliary(x,d,y,"routed")
        torch.testing.assert_close(plain,routed)
        args=(x,net.final.weight)
        g,h=torch.autograd.grad(plain,args,retain_graph=True)
        a,b=torch.autograd.grad(routed,args)
        torch.testing.assert_close(h,b)
        self.assertGreater(a.abs().sum().item(),0.)
        torch.testing.assert_close(g-a,(x.detach()+d.detach()-y).sign()/x.numel())

    def test_loss_modes(self):
        for mode in ("routed","preclip"):
            args=commands(Path("d"),"images",Path("out"),mode,1100)[0]
            self.assertEqual(args[args.index("--aux_mode")+1],mode)
            self.assertIn("--use_refinement_net",args)
        with self.assertRaises(ValueError):
            auxiliary(*([torch.zeros(1)]*3),"bad")

