import copy
import unittest
import numpy as np
from budget_paths import capacity, schedule, replay, pilot
from path_analysis import eval_f1, evaluate, load_split, VoICEVPolicy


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
        for bad in (243.0, 1.5, True, False, None, "10"):
            with self.assertRaises(ValueError):
                schedule(self.d, self.pol, bad, "wide")
        _, depth_np = schedule(self.d, self.pol, np.int64(243), "wide")
        self.assertEqual(depth_np.sum(), 243)

    def test_capacity_bounds(self):
        n = len(self.d["rank"])
        self.assertEqual(capacity(self.d, "wide"), n)
        self.assertEqual(capacity(self.d, "deep"), 2 * n)
        for mode in ["wide", "deep", "conflict", "support", "unresolved"]:
            cap = capacity(self.d, mode)
            self.assertGreaterEqual(cap, n)
            self.assertLessEqual(cap, 2 * n)
            _, depth_max = schedule(self.d, self.pol, cap, mode)
            self.assertEqual(int(depth_max.sum()), cap)
            with self.assertRaises(ValueError):
                schedule(self.d, self.pol, cap + 1, mode)
            if cap > n:
                _, depth_mid = schedule(self.d, self.pol, n + 1, mode)
                self.assertEqual(int(depth_mid.sum()), n + 1)

    def test_f1_and_oracle_upper_bound(self):
        r = evaluate(self.d, self.pol, 0.2)
        wide_net = r["wide"][0][4] - r["wide"][0][5]
        deep_ub = r["deep"][0][2] + r["deep"][0][3]
        self.assertEqual(wide_net - deep_ub, 15)
        f1 = eval_f1(self.d, self.pol, 0.2)
        self.assertGreater(f1["wide"][0], f1["deep"][0])
        self.assertGreater(f1["deep"][0], f1["base"])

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
