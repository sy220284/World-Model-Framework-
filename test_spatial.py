import math, time, json, unittest
import torch
from ywm import World
from ywm_spatial import SpatialWorld, spatial_edges

class SpatialTests(unittest.TestCase):
    def test_exact_edges(self):
        for seed in range(5):
            p=torch.randn(3,32,2,generator=torch.Generator().manual_seed(seed))
            d=(p[:,None]-p[:,:,None]).square().sum(-1)
            expected=((d<.65)&~torch.eye(32,dtype=torch.bool)[None]).nonzero()
            actual,_=spatial_edges(p,math.sqrt(.65))
            self.assertTrue(torch.equal(expected,actual))
    def test_forward_and_gradients(self):
        torch.manual_seed(7)
        a=World(); b=SpatialWorld(); b.load_state_dict(a.state_dict())
        x=torch.randn(3,24,4); u=torch.randn(3,24,2)
        y,e=a(x,u); z,f=b(x,u)
        self.assertEqual(e,f)
        torch.testing.assert_close(y,z)
        y.square().mean().backward(); z.square().mean().backward()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p.grad,q.grad)
    def test_empty_and_budget(self):
        x=torch.zeros(1,1,4); u=torch.zeros(1,1,2)
        self.assertEqual(SpatialWorld()(x,u)[1],0)
        x=torch.zeros(2,10,4); u=torch.zeros(2,10,2)
        self.assertEqual(SpatialWorld(max_neighbors=3)(x,u)[1],60)

def benchmark():
    torch.set_num_threads(1)
    rows=[]
    for n in (32,128,512,2048):
        p=torch.rand(1,n,2,generator=torch.Generator().manual_seed(7))*math.sqrt(n)
        start=time.perf_counter(); edges,candidates=spatial_edges(p,math.sqrt(.65))
        rows.append(dict(objects=n,dense_pairs=n*(n-1),candidate_pairs=candidates,
                         edges=len(edges),index_seconds=time.perf_counter()-start))
    print(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    suite=unittest.main(exit=False)
    if not suite.result.wasSuccessful(): raise SystemExit(1)
    benchmark()
