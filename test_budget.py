import unittest
from server import budget,replay
from report import select
from audit import score
from norm import normalize

class TestBudget(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(budget(0)['gain'],0)
        self.assertEqual(budget(100)['gain'],99)
        self.assertEqual(budget(20)['k'],243)
        self.assertEqual(budget(20)['gain'],38)
    def test_tie(self):
        self.assertEqual(select([1,1,1],2).tolist(),[True,True,False])
    def test_replay(self):
        self.assertEqual(replay(False)['before'],[1,0])
        self.assertEqual(replay(False)['after'],[0,0])
        self.assertEqual(replay(True)['before'],[3,4])
        self.assertEqual(replay(True)['after'],[2,0])
    def test_score(self):
        self.assertEqual(score('The Tennis!', ['tennis']),(1,1))
        self.assertEqual(score('', ['']),(0,0))
        self.assertEqual(normalize('3.14, a BOOK!'),'3.14 book')
    def test_monotonic(self):
        gains=[budget(i)['gain'] for i in range(101)]
        self.assertEqual(sorted(gains),gains)
