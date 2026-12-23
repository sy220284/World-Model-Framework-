import unittest
from ywm_birth import Birth,Capability
class Tests(unittest.TestCase):
    def engine(self):
        return Birth([Capability("inc",lambda x:x+1),Capability("double",lambda x:x*2)])
    def test_recursive(self):
        e=self.engine()
        a=e.discover([(1,4),(2,6)],[(3,8),(5,12)])
        self.assertIsNotNone(a)
        b=e.discover([(1,8),(2,12)],[(3,16),(5,24)])
        self.assertIsNotNone(b)
        self.assertGreater(b.depth,a.depth)
        self.assertIn(a.name,b.parents)
    def test_reject(self):
        e=self.engine()
        self.assertIsNone(e.discover([(1,4),(2,6)],[(3,99)]))
        self.assertEqual(len(e.library),2)
    def test_budget(self):
        e=self.engine()
        self.assertIsNone(e.discover([(1,100)],[(2,200)],budget=1))
        self.assertEqual(e.evaluations,1)
if __name__=='__main__': unittest.main()
