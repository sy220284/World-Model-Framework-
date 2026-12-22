import unittest
import torch
from ywm_spatial import SpatialWorld
from ywm_multiscale import MultiScaleWorld,budget_for_uncertainty
class Tests(unittest.TestCase):
    def test_initial_equivalence(self):
        a=SpatialWorld(max_neighbors=16)
        b=MultiScaleWorld()
        b.load_state_dict(a.state_dict(),strict=False)
        x=torch.randn(2,32,4); u=torch.randn(2,32,2)
        y,e=a(x,u); z,f=b(x,u)
        torch.testing.assert_close(y,z)
        self.assertEqual(e,f)
        z.square().mean().backward()
        self.assertTrue(torch.isfinite(b.coarse[-1].weight.grad).all())
    def test_budget(self):
        self.assertEqual(budget_for_uncertainty(0),4)
        self.assertEqual(budget_for_uncertainty(.005),18)
        self.assertEqual(budget_for_uncertainty(.1),32)
        with self.assertRaises(ValueError): budget_for_uncertainty(-1)
if __name__=='__main__': unittest.main()
