"""Unit & anti-leakage invariant test suite for StudyRAG VoI-CEV (V3)."""
import itertools
import unittest
import numpy as np

from evidence_graph import (
    aggregate_passage_spans,
    build_evidence_graph,
    conflict,
    evaluate,
    extract_span_sentence,
    normalize,
)
from voi_policy import VoICEVPolicy, exact_knapsack, first_k, greedy_budget, pack_arrays


class TestEvidenceGraph(unittest.TestCase):
    def test_normalize_and_empty_em_guard(self):
        self.assertEqual(normalize('The "CMMI."'), 'cmmi')
        self.assertEqual(normalize('!!!'), '')
        # Guard against empty==empty false EM=1 bug
        self.assertEqual(evaluate('...', ['!!!']), [0, 0.0])
        self.assertEqual(evaluate('CMMI.', ['CMMI']), [1, 1.0])
        self.assertEqual(evaluate('15.244 grams', ['15.244 grams']), [1, 1.0])

    def test_conflict_multilingual_and_plurals(self):
        # Hindi quantity + plural English word 'Thousands' must NOT trigger false conflict
        self.assertEqual(conflict('कितने लोग घायल हुए?', 'Thousands'), 0)
        self.assertEqual(conflict('कितने लोग घायल हुए?', 'Twenty-five'), 0)
        self.assertEqual(conflict('किस वर्ष इसका गठन हुआ?', 'Albert Einstein'), 1)
        # Chinese numeric/year questions
        self.assertEqual(conflict('该组织成立于哪一年？', '1994'), 0)
        self.assertEqual(conflict('该组织成立于哪一年？', 'London'), 1)
        self.assertEqual(conflict('有多少人参加了会议？', 'hundreds of delegates'), 0)

    def test_distinct_margin_fixes_duplicate_mention_collapse(self):
        # Reproduce the #829 Chaman failure mode where 'Chaman' appears twice in Doc 1
        doc = 'Chaman is the capital. After Quetta, Chaman is the second-largest city.'
        lo1, hi1 = doc.index('Chaman'), doc.index('Chaman') + 6
        lo2 = doc.rindex('Chaman')
        hi2 = lo2 + 6
        lo3, hi3 = doc.index('Quetta'), doc.index('Quetta') + 6
        agg = aggregate_passage_spans(doc, {(lo1, hi1): 9.875, (lo2, hi2): 9.588, (lo3, hi3): 6.438})
        self.assertEqual(agg['text'], 'Chaman')
        self.assertAlmostEqual(agg['raw_margin'], 0.287, places=3)
        self.assertAlmostEqual(agg['distinct_margin'], 3.437, places=3)
        self.assertEqual(agg['corroboration'], 2)

    def test_evidence_graph_provenance_and_local_sentence(self):
        d0 = 'Chaat masala is a spice mix containing chili powder.'
        d1 = 'ISO 15504 defines SPICE. SPICE is used much like CMMI. It models processes.'
        c0 = dict(text='chili powder', lo=d0.index('chili powder'), hi=d0.index('chili powder') + 12, corroboration=1)
        c1 = dict(text='CMMI', lo=d1.index('CMMI'), hi=d1.index('CMMI') + 4, corroboration=1)
        edges = build_evidence_graph('Spice का इस्तेमाल किसके समान किया जाता है?', [0.80, 0.79], [d0, d1], [c0, c1])
        self.assertEqual(edges[-1], ['a0', 'different', 'a1'])
        sent = extract_span_sentence(d1, c1['lo'], c1['hi'])
        self.assertIn('[CMMI]', sent)


class TestKnapsackAndAntiLeakage(unittest.TestCase):
    def test_exact_knapsack_matches_bruteforce_and_rejects_nonpositive(self):
        rng = np.random.default_rng(2026)
        for n in range(1, 10):
            for _ in range(12):
                costs = rng.integers(1, 20, size=n)
                vals = rng.uniform(-2.0, 10.0, size=n)
                limit = int(rng.integers(0, 50))
                sel = exact_knapsack(vals, costs, limit)
                self.assertLessEqual(int(costs[sel].sum()), limit)
                self.assertTrue(np.all(vals[sel] > 0))
                best = 0.0
                for bits in itertools.product((0, 1), repeat=n):
                    m = np.array(bits, dtype=bool)
                    if costs[m].sum() <= limit:
                        best = max(best, float(vals[m].sum()))
                self.assertAlmostEqual(float(vals[sel].sum()), best, places=6)

        with self.assertRaises(ValueError):
            exact_knapsack([1.0], [0], 5)
        with self.assertRaises(ValueError):
            exact_knapsack([1.0], [2], -1)

    def test_stage1_zero_postread_and_ce_leakage(self):
        """Mutating passage 2..5 reader scores, answers, and ALL CE scores MUST NOT change Stage-1 VoI."""
        rng = np.random.default_rng(7)
        rows = []
        for i in range(60):
            cands = []
            for j in range(5):
                em = int((i + j) % 3 == 0)
                cands.append(dict(
                    text=f'ans_{i}_{j}', norm=f'ans_{i}_{j}',
                    logit=float(rng.normal(2.0 if em else -1.0, 2.0)),
                    null_min=float(rng.normal(0.0, 1.0)),
                    ans_score=float(rng.normal(3.0 if em else -2.0, 2.0)),
                    raw_margin=float(abs(rng.normal(1.5, 1.0))),
                    distinct_margin=float(abs(rng.normal(2.0, 1.0))),
                    corroboration=int(rng.integers(1, 4)),
                    entropy=float(abs(rng.normal(0.8, 0.3))),
                    ce=float(rng.normal(1.0 if em else -1.0, 1.5)),
                    ce_local=float(rng.normal(0.5 if em else -0.5, 1.0)),
                    token_cost=int(rng.integers(80, 420)),
                    conflict=int(rng.integers(0, 2)),
                    em_f1=[em, float(em)],
                ))
            rows.append(dict(
                uid=f'q{i}', title=f'art_{i // 3}', q='test?',
                scores=sorted(rng.uniform(0.65, 0.90, 5).tolist(), reverse=True),
                rank=int(rng.integers(1, 7)),
                cands=cands,
                gold=dict(em_f1=[1, 1.0]),
            ))

        d_dev = pack_arrays(rows)
        pol = VoICEVPolicy(d_dev, top_k=5)
        v_orig = pol.voi_scores(d_dev)

        # Corrupt ALL passage 2..5 reader features and ALL Cross-Encoder scores (including doc 0 CE!)
        mutated = [dict(r, cands=[dict(c) for c in r['cands']]) for r in rows]
        for r in mutated:
            r['cands'][0]['ce'] = -999.0
            r['cands'][0]['ce_local'] = 999.0
            for j in range(1, 5):
                r['cands'][j]['logit'] = 1234.5
                r['cands'][j]['ans_score'] = -1234.5
                r['cands'][j]['distinct_margin'] = 99.0
                r['cands'][j]['ce'] = 999.0
                r['cands'][j]['conflict'] = 1 - r['cands'][j]['conflict']
        d_mut = pack_arrays(mutated)
        v_mut = pol.voi_scores(d_mut)
        np.testing.assert_allclose(v_orig, v_mut, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
