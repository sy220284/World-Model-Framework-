import unittest
import torch
from ywm import sample
from ywm_laws import LawModel
from ywm_env import Environment,Perception,parse_goal
from ywm_system import System
class Tests(unittest.TestCase):
    def test_perception(self):
        e=Environment()
        p=Perception()
        x=p.observe(e.render(),e.state[:,2:])
        torch.testing.assert_close(x,e.state,atol=1e-4,rtol=0)
        e.step(torch.zeros(8,2))
        torch.testing.assert_close(p.observe(e.render()),e.state,atol=1e-4,rtol=0)
    def test_control(self):
        torch.set_num_threads(1)
        x,a=sample(64,8,5,1)
        m=LawModel().fit(x[:,:-1].flatten(0,1),a.flatten(0,1),x[:,1:].flatten(0,1))
        controlled=[]; baseline=[]
        for seed in (7,8,9):
            s=System(m,Environment(seed=seed),seed=seed)
            controlled.append(s.run('move object 0 to 0.5 0.5')['final_distance'])
            baseline.append(s.run('move object 0 to 0.5 0.5',control=False)['final_distance'])
            self.assertEqual(len(s.replay.items),2)
        print(dict(controlled=controlled,baseline=baseline))
        self.assertLess(sum(controlled),sum(baseline))
    def test_language(self):
        with self.assertRaises(ValueError): parse_goal('move object 0 to nan 1')
if __name__=='__main__': unittest.main()
