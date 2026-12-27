import copy
import unittest
import numpy as np
from budget_paths import schedule, replay, pilot
from path_analysis import evaluate, load_split, VoICEVPolicy


class TestPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pol = VoICEVPolicy(load_split("dev_v3", "ce_mm")[0])
        cls.d = load_split("test_v3", "ce_mm")[0]

    def test_fold_counts(self):
        self.assertEqual(pilot()["wide"], [100, 0, 16, 0, 16, 1, 203, 218])

    def test_budget_and_no_future_answers(self):
        for mode in ["wide", "deep", "conflict", "support", "unresolved"]:
            alt, depth = schedule(self.d, self.pol, 243, mode)
            self.assertEqual(depth.sum(), 243)
            x = copy.deepcopy(self.d)
            x["rank"].fill(5)
            x["em"].fill(0)
            x["f1"].fill(0)
            x["gold_em"].fill(0)
            for i, k in enumerate(depth):
                for j in set(range(1, 5)) - set(alt[i, :k]):
                    x["ans_sc"][i, j] = 1000
                    x["norms"][i][j] = -1
            np.testing.assert_array_equal(schedule(x, self.pol, 243, mode)[1], depth)

    def test_zero_and_invalid(self):
        a = replay(self.d, self.pol, 0, "wide")
        np.testing.assert_array_equal(a[:, -1], a[:, -2])
        with self.assertRaises(ValueError):
            schedule(self.d, self.pol, -1, "deep")

    def test_matched(self):
        r = evaluate(self.d, self.pol, 0.2)
        self.assertEqual(r["matched"][0][:2], [144, 143])
        self.assertEqual(r["deep"][1][:2], [20, 3])
        for counts, _ in r.values():
            self.assertLessEqual(counts[4], counts[2] + counts[3])
            self.assertEqual(counts[4] - counts[5], counts[7] - counts[6])

    def test_alignment(self):
        uids = [
            [x["uid"] for x in load_split("aligned_" + l, "ce_mm")[1]]
            for l in ("en", "de", "es", "hi")
        ]
        self.assertEqual(len(set(uids[0])), 95)
        for ids in uids[1:]:
            self.assertEqual(uids[0], ids)
