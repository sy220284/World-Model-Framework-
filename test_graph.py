import unittest
from ywm_graph import Graph,Node
class Tests(unittest.TestCase):
    def test_discovery(self):
        g=Graph()
        g.register(Node("inc","number","number",lambda x:x+1))
        g.register(Node("double","number","number",lambda x:x*2))
        score=lambda a,b:(a-b)**2
        a=g.discover("number","number",[(1,(1,4)),(2,(2,6))],[(3,(3,8))],score)
        self.assertIsNotNone(a)
        b=g.discover("number","number",[(4,(1,8)),(5,(2,12))],[(6,(3,16))],score)
        self.assertIsNotNone(b)
        self.assertIn(a.name,b.parents)
        self.assertEqual(g.execute(b.name,5),24)
        with self.assertRaises(ValueError): g.execute(b.name,5,budget=1)
    def test_types(self):
        g=Graph()
        with self.assertRaises(ValueError):
            g.compose(Node("a","x","y",lambda x:x),Node("b","z","x",lambda x:x))
if __name__=="__main__": unittest.main()
