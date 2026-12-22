import unittest
import torch
from ywm import World,sample
from ywm_memory import Replay,adapt
class Tests(unittest.TestCase):
    def test_replay(self):
        x,a=sample(20,4,2,1)
        r=Replay(5);r.add(x,a)
        self.assertEqual(len(r.items),5)
        self.assertEqual(r.seen,20)
        self.assertEqual(r.sample(3)[0].shape,(3,3,4,4))
    def test_transaction(self):
        torch.manual_seed(7)
        m=World()
        x,a=sample(8,4,2,1)
        with torch.no_grad():
            y,_=m.rollout(x[:,0],a)
        exact=torch.cat([x[:,:1],y],1)
        old={k:v.clone() for k,v in m.state_dict().items()}
        result=adapt(m,(x,a),(exact,a),(exact,a),steps=2)
        self.assertFalse(result['accepted'])
        for k,v in m.state_dict().items(): torch.testing.assert_close(v,old[k],rtol=0,atol=0)
    def test_accept(self):
        torch.manual_seed(7)
        m=World(); target=World();target.load_state_dict(m.state_dict())
        with torch.no_grad(): target.adapter.weight.fill_(.01)
        def data(seed):
            x,a=sample(16,4,2,seed)
            with torch.no_grad(): y,_=target.rollout(x[:,0],a)
            return torch.cat([x[:,:1],y],1),a
        r=Replay(16);r.add(*data(4))
        result=adapt(m,data(1),data(2),data(3),replay=r,steps=30)
        self.assertTrue(result['accepted'],result)
if __name__=='__main__': unittest.main()
