"""Validation of paired contrasts and the separation of labels from decisions."""
import unittest
import numpy as np
from run_v3_experiments import load_split, first_k, VoICEVPolicy, score_policy
from voi_policy import stage1_features_v3, stage2_pair_features


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev, _ = load_split('dev_v3', 'ce_mm')
        cls.model = VoICEVPolicy(dev, top_k=5, use_ce=True)

    def test_labels_do_not_enter_decisions(self):
        d, _ = load_split('test_v3', 'ce_mm')
        changed = dict(d)
        for k in ('em', 'f1', 'gold_em', 'gold_f1', 'rank'):
            changed[k] = np.zeros_like(d[k])
        a = self.model.select_alt(d)
        for feature in (stage1_features_v3, self.model.voi_scores, self.model.select_alt,
                        lambda x: stage2_pair_features(x, a),
                        lambda x: self.model.decide_swap(x, a)):
            np.testing.assert_array_equal(feature(d), feature(changed))

    def test_same_gate_opportunities_and_risk(self):
        for name, expected in [('test_v3', (30,46,12,8)), ('expanded_v3', (28,39,12,13)),
                               ('blind_zhen_v3', (37,61,19,18))]:
            with self.subTest(split=name):
                d, rows = load_split(name, 'ce_mm')
                k = round(.2 * len(rows))
                mask = first_k(-self.model.voi_scores(d), k)
                other = first_k(-self.model.stage1_probs(d)[0], k)
                a = self.model.select_alt(d)
                sw = self.model.decide_swap(d, a)
                y = d['em'][:, 0]
                alt = d['em'][np.arange(len(rows)), a]
                self.assertEqual(mask.sum(), k)
                self.assertEqual(other.sum(), k)
                v, r = [np.where(m & sw, alt, y) for m in (mask, other)]
                opportunities = []
                for idx in (np.ones_like(a), a):
                    count = score_policy(d, mask, idx, sw)['opp']
                    self.assertEqual(count, np.count_nonzero(mask & (y == 0) &
                                     (d['em'][np.arange(len(rows)),idx] == 1)))
                    opportunities.append(count)
                self.assertEqual((*opportunities, sum(v > r), sum(v < r)), expected)


if __name__ == '__main__':
    unittest.main()
