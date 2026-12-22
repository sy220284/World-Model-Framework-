import unittest
import torch
from ywm import sample,evaluate
from ywm_laws import LawModel
class Tests(unittest.TestCase):
    def test_identification(self):
        x,a=sample(64,8,5,1)
        model=LawModel().fit(x[:,:-1].flatten(0,1),a.flatten(0,1),x[:,1:].flatten(0,1))
        torch.testing.assert_close(model.coefficients,torch.tensor([.98,1.,.025,0.],dtype=torch.float64),atol=1e-5,rtol=1e-5)
        for n in (8,12,24):
            x,a=sample(32,n,8,2)
            result=evaluate(model,x,a)
            print(n,result)
            self.assertLess(result['mse'],1e-9)
    def test_unidentifiable(self):
        x=torch.zeros(2,3,4); a=torch.zeros(2,3,2)
        with self.assertRaises(ValueError): LawModel().fit(x,a,x)
if __name__=='__main__': unittest.main()
