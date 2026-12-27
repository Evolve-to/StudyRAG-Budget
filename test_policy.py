import itertools,unittest
import numpy as np
from policy import *
from evidence import evaluate,graph,conflict,normalize

class PolicyTest(unittest.TestCase):
    def test_exact_knapsack(self):
        gen=np.random.default_rng(24)
        for n in range(1,10):
            for _ in range(10):
                w=gen.integers(1,23,n)
                v=gen.integers(0,10,n).astype(float)
                b=int(gen.integers(0,55))
                selected=pack(v,w,b)
                optimum=max(np.dot(v,mask) for mask in itertools.product([0,1],repeat=n) if np.dot(w,mask)<=b)
                self.assertLessEqual(sum(w[selected]),b)
                self.assertEqual(sum(v[selected]),optimum)
    def test_no_lookahead(self):
        dev=data('dev')
        model=Policy(dev)
        x,y,r,c=arrays(dev)
        p=model.priority(x[:,0],x[:,1,0])
        x[:,1,1:]=1e8
        y[:]=0
        for key,val in model.priority(x[:,0],x[:,1,0]).items():
            np.testing.assert_array_equal(p[key],val)
    def test_marks(self):
        self.assertEqual(conflict('किस वर्ष','2007'),0)
        self.assertEqual(conflict('किस वर्ष','London'),1)
        self.assertEqual(normalize('The U.S.!'),'us')
        self.assertEqual(evaluate('A river',['the river']),[1,1])
        self.assertEqual(evaluate('blue river',['river']),[0,2/3])
    def test_trace(self):
        item=dict(lo=0,hi=3,text='123')
        self.assertEqual(graph('q',['1234','123'],[item,item])[-1][1],'same')
        with self.assertRaises(AssertionError):graph('q',['xyz'],[item])
    def test_equal_predictions(self):
        model=Policy(data('dev'))
        x=arrays(data('dev'))[0]
        self.assertFalse(model.choose(x,np.ones(len(x),bool)).any())
    def test_budget(self):
        self.assertEqual(first_k([3,1,1,1],2).tolist(),[False,True,True,False])
        self.assertFalse(first_k([1],0)[0])
