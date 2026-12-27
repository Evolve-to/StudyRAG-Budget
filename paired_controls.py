"""Paired ablations with a fixed reader, budget and development split."""
import csv
import numpy as np
from common import E, save
from run_v3_experiments import load_split, fit_v2_baseline, paired_compare
from voi_policy import VoICEVPolicy, first_k


def analyze(d, raw, five, two, baseline):
    n = len(raw)
    i = np.arange(n)
    k = round(.2 * n)
    alt = five.select_alt(d)
    second = np.ones(n, dtype=int)
    sw = five.decide_swap(d, alt)
    sw2 = two.decide_swap(d, second)
    v = -five.voi_scores(d)
    r = -five.stage1_probs(d)[0]
    bp, bs = baseline(d)
    mask = first_k(v, k)
    y = d['em'][:, 0]
    f = d['f1'][:, 0]

    def outcomes(key, idx, decision):
        return np.where(first_k(key, k) & decision, d['em'][i, idx], y).astype(int)

    def comparison(key, idx, decision):
        return paired_compare(y, f, v, d['em'][i, alt], d['f1'][i, alt], sw,
                              key, d['em'][i, idx], d['f1'][i, idx], decision, k, k)

    def opportunity(idx):
        return (mask & (y == 0) & (d['em'][i, idx] == 1)).astype(int)

    o2, o5 = opportunity(second), opportunity(alt)
    result = dict(n=n, k=k, risk=comparison(r, alt, sw),
                  second=comparison(v, second, sw2),
                  baseline=comparison(-bp, second, bs),
                  opp_second=int(o2.sum()), opp_five=int(o5.sum()))
    records = zip([x['uid'] for x in raw], mask.astype(int), first_k(r,k).astype(int),
                  alt + 1, y.astype(int), outcomes(-bp, second, bs),
                  outcomes(r, alt, sw), outcomes(v, second, sw2),
                  outcomes(v, alt, sw), o2, o5)
    return result, records


def main():
    dev, _ = load_split('dev_v3', 'ce_mm')
    five = VoICEVPolicy(dev, use_ce=True, top_k=5)
    two = VoICEVPolicy(dev, use_ce=True, top_k=2)
    baseline = fit_v2_baseline(dev)
    report = dict(tau5=five.tau, tau2=two.tau, rho=five.rho_star, splits={})
    with (E / 'paired_rows.csv').open('w', encoding='utf8', newline='') as out:
        w = csv.writer(out)
        w.writerow('split uid chosen_value chosen_risk best_alt_rank first baseline risk second five opp_second opp_five'.split())
        for name in ('test_v3', 'expanded_v3', 'blind_zhen_v3'):
            data, raw = load_split(name, 'ce_mm')
            result, rows = analyze(data, raw, five, two, baseline)
            report['splits'][name] = result
            w.writerows([name, *row] for row in rows)
    save(E / 'paired_controls.json', report)
    print(report)


if __name__ == '__main__':
    main()
