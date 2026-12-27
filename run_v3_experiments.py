"""Reproducible offline V3 evaluation across hi->en (TEST, EXPANDED) and zero-shot blind zh->en.

Reads anonymized compact pair records from `repo/v3_data/` (no network or model weights needed),
fits all VoI and arbiter parameters strictly on `hi->en dev` (507 questions, 217 articles),
and writes complete metrics, paired bootstrap 95% CIs, exact McNemar p-values, latency-matched
comparisons, proxy-token knapsack tables, and 30-trial dev subsampling stability to
`experiments/v3_summary.json`.
"""
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import E, load, save
from voi_policy import (
    VoICEVPolicy,
    exact_knapsack,
    first_k,
    greedy_budget,
    pack_arrays,
    stage1_features_v2,
    stage1_features_v3,
)

REFERENCE_DIR = Path(__file__).resolve().parent / 'v3_data'
DATA_DIR = Path(os.environ.get('STUDYRAG_FEATURES', REFERENCE_DIR))

# Measured single-query wall-clock latency on local RTX 5060 BF16 + CPU ONNX E5 (ms/query, 100-query mean)
LATENCY_MS = dict(e5=3.15, reader=23.14, mminilm_top5=10.29, bgem3_top5=55.84, mminilm_loc2=1.80)


def load_split(name: str, ce_key: str) -> dict:
    """Load compact anonymized split and bind `ce` to the chosen Cross-Encoder (`ce_mm` or `ce_bge`)."""
    raw = load(DATA_DIR / f'{name}.json')
    rows = []
    for r in raw:
        cands = []
        for c in r['cands']:
            c2 = dict(c)
            c2['ce'] = c[ce_key]
            c2['ce_local'] = c.get('ce_loc_mm', 0.0)
            cands.append(c2)
        rows.append(dict(
            uid=r['uid'], title=r['title_id'], scores=r['scores'], rank=r['rank'],
            cands=cands, gold=dict(em_f1=r['gold_em_f1']),
        ))
    return pack_arrays(rows), rows


def fit_v2_baseline(d_dev: dict):
    """Exact V2 baseline (P(R=2) Stage-1 + raw-sim Stage-2 LR) fitted on the same dev split."""
    z2 = stage1_features_v2(d_dev)
    sc1 = StandardScaler().fit(z2)
    m_r2 = LogisticRegression(C=1.0, max_iter=1000).fit(sc1.transform(z2), (d_dev['rank'] == 2).astype(int))
    f2 = np.stack([d_dev['s'][:, :2], d_dev['logit'][:, :2], d_dev['raw_m'][:, :2], d_dev['conf'][:, :2]], axis=-1).reshape(-1, 4)
    sc2 = StandardScaler().fit(f2)
    m_rd = LogisticRegression(C=1.0, max_iter=1000).fit(sc2.transform(f2), d_dev['em'][:, :2].ravel())

    def predict(d_ev: dict):
        p_r2 = m_r2.predict_proba(sc1.transform(stage1_features_v2(d_ev)))[:, 1]
        fe = np.stack([d_ev['s'][:, :2], d_ev['logit'][:, :2], d_ev['raw_m'][:, :2], d_ev['conf'][:, :2]], axis=-1).reshape(-1, 4)
        pr = m_rd.predict_proba(sc2.transform(fe))[:, 1].reshape(-1, 2)
        same = np.array([d_ev['norms'][i][0] == d_ev['norms'][i][1] for i in range(len(d_ev['rank']))])
        swap = (~same) & (pr[:, 1] > pr[:, 0])
        return p_r2, swap

    return predict


def score_policy(d: dict, mask: np.ndarray, alt_idx: np.ndarray, swap: np.ndarray,
                 ce_toks_per_q: np.ndarray = None, avg_ms: float = 0.0) -> dict:
    n = len(d['rank'])
    ar = np.arange(n)
    y0, f0 = d['em'][:, 0], d['f1'][:, 0]
    y1, f1 = d['em'][ar, alt_idx], d['f1'][ar, alt_idx]
    use_alt = mask & swap
    em_p = np.where(use_alt, y1, y0)
    f1_p = np.where(use_alt, f1, f0)
    delta = em_p - y0
    fixes = int((delta > 0).sum())
    losses = int((delta < 0).sum())
    opp = int((mask & (y0 == 0) & (y1 == 1)).sum())
    hits = int(((d['rank'] == 1) | (mask & (d['rank'] == (alt_idx + 1)))).sum())
    p_mcn = float(binomtest(fixes, fixes + losses).pvalue) if (fixes + losses) > 0 else 1.0
    read_tok = int(d['cost'][ar, alt_idx][mask].sum())
    ce_tok = int(ce_toks_per_q[mask].sum()) if ce_toks_per_q is not None else 0
    return dict(
        k=int(mask.sum()), pct=round(100.0 * mask.mean(), 2),
        read_tok=read_tok, ce_tok=ce_tok, total_extra_tok=read_tok + ce_tok,
        avg_ms=round(avg_ms, 2), hits=hits, hit_pct=round(100.0 * hits / n, 2),
        opp=opp, fixes=fixes, losses=losses, net=fixes - losses,
        correct=int(em_p.sum()), em=round(100.0 * em_p.mean(), 2), f1=round(100.0 * f1_p.mean(), 2),
        p_mcnemar_vs_first=round(p_mcn, 6),
    )


def paired_compare(em0, f10, key_a, alt_a_em, alt_a_f1, sw_a,
                   key_b, alt_b_em, alt_b_f1, sw_b, k_a: int, k_b: int, n_boot: int = 5000) -> dict:
    """Exact McNemar p-value + 5,000-resample re-ranked paired Bootstrap 95% CI."""
    n = len(em0)
    ma0 = first_k(key_a, k_a) & sw_a
    mb0 = first_k(key_b, k_b) & sw_b
    pa0 = np.where(ma0, alt_a_em, em0)
    pb0 = np.where(mb0, alt_b_em, em0)
    diff0 = pa0 - pb0
    wins, loss = int((diff0 > 0).sum()), int((diff0 < 0).sum())
    p_mcn = float(binomtest(wins, wins + loss).pvalue) if (wins + loss) > 0 else 1.0

    rng = np.random.default_rng(42)
    d_em, d_f1 = [], []
    for _ in range(n_boot):
        ix = rng.integers(n, size=n)
        ma = first_k(key_a[ix], k_a) & sw_a[ix]
        mb = first_k(key_b[ix], k_b) & sw_b[ix]
        pa_e = np.where(ma, alt_a_em[ix], em0[ix])
        pb_e = np.where(mb, alt_b_em[ix], em0[ix])
        pa_f = np.where(ma, alt_a_f1[ix], f10[ix])
        pb_f = np.where(mb, alt_b_f1[ix], f10[ix])
        d_em.append((pa_e - pb_e).mean() * 100.0)
        d_f1.append((pa_f - pb_f).mean() * 100.0)
    return dict(
        wins=wins, losses=loss, net=wins - loss,
        delta_em_pp=round(float((pa0 - pb0).mean() * 100.0), 2),
        p_mcnemar=round(p_mcn, 6),
        ci95_em_pp=np.round(np.quantile(d_em, [0.025, 0.975]), 2).tolist(),
        ci95_f1_pp=np.round(np.quantile(d_f1, [0.025, 0.975]), 2).tolist(),
    )


def run_mbert_ablation() -> dict:
    """Reproduce V2 mBERT-XQuAD-v1 vs adding our CEV arbiter (isolating arbiter effect alone)."""
    mbert_file = REFERENCE_DIR / 'mbert_cev_ablation.json'
    if not mbert_file.exists():
        return {}
    blob = load(mbert_file)
    out = {}
    for ce_key in ('ce_mm', 'ce_bge'):
        dev = blob['dev']
        def f1m(rs): return np.array([[r['s0'], r['s0'] - r['s1'], r['l0'], r['m0'], r['h0']] for r in rs])
        def f2m(rs): return np.array([[r['s1'] - r['s0'], r['l1'] - r['l0'], r['l0'], r['l1'], r['m1'] - r['m0'], r['h0'] - r['h1'], r[ce_key + '1'] - r[ce_key + '0'], r[ce_key + '0'], r[ce_key + '1']] for r in rs])
        sc1 = StandardScaler().fit(f1m(dev))
        m_r2 = LogisticRegression(C=1.0).fit(sc1.transform(f1m(dev)), [r['rank'] == 2 for r in dev])
        X2d = f2m(dev)
        y0d, y1d = np.array([r['em0'] for r in dev]), np.array([r['em1'] for r in dev])
        samed = np.array([r['same'] for r in dev])
        oof = np.zeros(len(dev))
        for tr, va in GroupKFold(n_splits=5).split(X2d, y1d, [r['title_id'] for r in dev]):
            disc = tr[y0d[tr] != y1d[tr]]
            sc = StandardScaler().fit(X2d[disc])
            clf = LogisticRegression(C=0.5).fit(sc.transform(X2d[disc]), (y1d[disc] == 1).astype(int))
            oof[va] = clf.predict_proba(sc.transform(X2d[va]))[:, 1]
        best_tau, best_net = 0.5, -1e9
        for tau in np.linspace(0.20, 0.85, 66):
            net = float(((y1d - y0d) * ((~samed) & (oof > tau))).sum())
            if net > best_net:
                best_net, best_tau = net, float(tau)
        disc_all = np.where(y0d != y1d)[0]
        sc2 = StandardScaler().fit(X2d[disc_all])
        clf2 = LogisticRegression(C=0.5).fit(sc2.transform(X2d[disc_all]), (y1d[disc_all] == 1).astype(int))

        res_ce = dict(dev_tau=round(best_tau, 2))
        for sname in ('test', 'expanded'):
            ev = blob[sname]
            p_r2 = m_r2.predict_proba(sc1.transform(f1m(ev)))[:, 1]
            sw = (~np.array([r['same'] for r in ev])) & (clf2.predict_proba(sc2.transform(f2m(ev)))[:, 1] > best_tau)
            y0, y1 = np.array([r['em0'] for r in ev]), np.array([r['em1'] for r in ev])
            f0, f1 = np.array([r['f10'] for r in ev]), np.array([r['f11'] for r in ev])
            k = round(0.2 * len(ev))
            s_out = {}
            for lbl, mask in [('k20', first_k(-p_r2, k)), ('all', np.ones(len(ev), bool))]:
                pe = np.where(mask & sw, y1, y0)
                pf = np.where(mask & sw, f1, f0)
                g, l = int(((pe - y0) > 0).sum()), int(((pe - y0) < 0).sum())
                p = float(binomtest(g, g + l).pvalue) if (g + l) else 1.0
                s_out[lbl] = dict(fixes=g, losses=l, net=g - l, em=round(100 * pe.mean(), 2), f1=round(100 * pf.mean(), 2), p_mcnemar=round(p, 6))
            res_ce[sname] = s_out
        out[ce_key] = res_ce
    return out


def main():
    summary = dict(latency_ms=LATENCY_MS, mbert_ablation=run_mbert_ablation(), models={})
    base_ms = LATENCY_MS['e5'] + LATENCY_MS['reader']

    for ce_tag, ce_key, ce5_ms in [
        ('mminilm', 'ce_mm', LATENCY_MS['mminilm_top5']),
        ('bgem3', 'ce_bge', LATENCY_MS['bgem3_top5']),
    ]:
        d_dev, raw_dev = load_split('dev_v3', ce_key)
        v2_pred = fit_v2_baseline(d_dev)

        pol_t2_noce = VoICEVPolicy(d_dev, use_ce=False, top_k=2)
        pol_t2_ce = VoICEVPolicy(d_dev, use_ce=True, top_k=2)
        pol_t5 = VoICEVPolicy(d_dev, use_ce=True, use_local_ce=False, top_k=5)
        pol_t5_norule = VoICEVPolicy(d_dev, use_ce=True, use_local_ce=False, use_rule=False, top_k=5)
        pol_t5_loc = VoICEVPolicy(d_dev, use_ce=True, use_local_ce=True, top_k=5) if ce_tag == 'mminilm' else None

        m_res = dict(
            dev_tau_t2_noce=round(pol_t2_noce.tau, 2),
            dev_tau_t2_ce=round(pol_t2_ce.tau, 2),
            dev_tau_t5=round(pol_t5.tau, 2),
            dev_tau_t5_loc=round(pol_t5_loc.tau, 2) if pol_t5_loc else None,
            dev_rho_star=round(pol_t5.rho_star, 6),
            splits={},
        )

        for sname in ('test_v3', 'expanded_v3', 'blind_zhen_v3'):
            d_ev, _ = load_split(sname, ce_key)
            n = len(d_ev['rank'])
            ar = np.arange(n)
            k20 = round(0.20 * n)
            alt_r2 = np.ones(n, dtype=np.int64)
            alt_ce = pol_t5.select_alt(d_ev)
            # Proxy CE token count: sum of all 5 retrieved passage tokens per escalated query
            ce_toks_5 = d_ev['cost'].sum(axis=1)
            ce_toks_2 = d_ev['cost'][:, :2].sum(axis=1)

            same_r2 = np.array([d_ev['norms'][i][0] == d_ev['norms'][i][1] for i in range(n)])
            raw_r2_sw = (~same_r2) & (d_ev['logit'][:, 1] > d_ev['logit'][:, 0])
            ans_r2_sw = (~same_r2) & (d_ev['ans_sc'][:, 1] > d_ev['ans_sc'][:, 0])
            p_v2, sw_v2 = v2_pred(d_ev)

            p_err, p_pool = pol_t5.stage1_probs(d_ev)
            voi_t2 = pol_t2_ce.voi_scores(d_ev)
            voi_t5 = pol_t5.voi_scores(d_ev)
            proto_key = pol_t5.prototype_key(d_ev)
            gap_key = d_ev['s'][:, 0] - d_ev['s'][:, 1]
            low_key = d_ev['s'][:, 0]

            sw_t2_noce = pol_t2_noce.decide_swap(d_ev, alt_r2)
            sw_t2_ce = pol_t2_ce.decide_swap(d_ev, alt_r2)
            sw_t5 = pol_t5.decide_swap(d_ev, alt_ce)
            sw_t5_norule = pol_t5_norule.decide_swap(d_ev, alt_ce)
            sw_t5_loc = pol_t5_loc.decide_swap(d_ev, alt_ce) if pol_t5_loc else None

            zero = np.zeros(n, dtype=bool)
            full = np.ones(n, dtype=bool)
            lat20_t2 = base_ms + 0.20 * LATENCY_MS['reader']
            lat20_t5 = base_ms + 0.20 * (ce5_ms + LATENCY_MS['reader'])
            frac_eq = min(1.0, 0.20 * (1.0 + ce5_ms / LATENCY_MS['reader']))
            keq = round(frac_eq * n)

            methods = dict(
                first=score_policy(d_ev, zero, alt_r2, raw_r2_sw, avg_ms=base_ms),
                gold_only=dict(em=round(100.0 * d_ev['gold_em'].mean(), 2), f1=round(100.0 * d_ev['gold_f1'].mean(), 2), hits=n),
                gap_raw_t2=score_policy(d_ev, first_k(gap_key, k20), alt_r2, raw_r2_sw, avg_ms=lat20_t2),
                low_raw_t2=score_policy(d_ev, first_k(low_key, k20), alt_r2, raw_r2_sw, avg_ms=lat20_t2),
                v2_cal_t2=score_policy(d_ev, first_k(-p_v2, k20), alt_r2, sw_v2, avg_ms=lat20_t2),
                risk_ans_t2=score_policy(d_ev, first_k(-p_err, k20), alt_r2, ans_r2_sw, avg_ms=lat20_t2),
                voi_noce_t2=score_policy(d_ev, first_k(-voi_t2, k20), alt_r2, sw_t2_noce, avg_ms=lat20_t2),
                voi_cev_t2=score_policy(d_ev, first_k(-voi_t2, k20), alt_r2, sw_t2_ce, ce_toks_2, avg_ms=lat20_t2 + 0.20 * ce5_ms * 0.4),
                full_raw_t2=score_policy(d_ev, full, alt_r2, raw_r2_sw, avg_ms=base_ms + LATENCY_MS['reader']),
                full_cev_t2=score_policy(d_ev, full, alt_r2, sw_t2_ce, ce_toks_2, avg_ms=base_ms + LATENCY_MS['reader'] + ce5_ms * 0.4),
                gap_cev_t5=score_policy(d_ev, first_k(gap_key, k20), alt_ce, sw_t5, ce_toks_5, avg_ms=lat20_t5),
                risk_cev_t5=score_policy(d_ev, first_k(-p_err, k20), alt_ce, sw_t5, ce_toks_5, avg_ms=lat20_t5),
                proto_cev_t5=score_policy(d_ev, first_k(proto_key, k20), alt_ce, sw_t5, ce_toks_5, avg_ms=lat20_t5),
                voi_cev_t5=score_policy(d_ev, first_k(-voi_t5, k20), alt_ce, sw_t5, ce_toks_5, avg_ms=lat20_t5),
                voi_cev_t5_norule=score_policy(d_ev, first_k(-voi_t5, k20), alt_ce, sw_t5_norule, ce_toks_5, avg_ms=lat20_t5),
                voi_cev_t5_30=score_policy(d_ev, first_k(-voi_t5, round(0.30 * n)), alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + 0.30 * (ce5_ms + LATENCY_MS['reader'])),
                voi_cev_t5_40=score_policy(d_ev, first_k(-voi_t5, round(0.40 * n)), alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + 0.40 * (ce5_ms + LATENCY_MS['reader'])),
                full_cev_t5=score_policy(d_ev, full, alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + ce5_ms + LATENCY_MS['reader']),
                v2_cal_t2_eqlat=score_policy(d_ev, first_k(-p_v2, keq), alt_r2, sw_v2, avg_ms=lat20_t5),
                voi_noce_t2_eqlat=score_policy(d_ev, first_k(-voi_t2, keq), alt_r2, sw_t2_noce, avg_ms=lat20_t5),
            )
            if pol_t5_loc is not None:
                methods['voi_cev_t5_loc20'] = score_policy(d_ev, first_k(-voi_t5, k20), alt_ce, sw_t5_loc, ce_toks_5, avg_ms=lat20_t5 + 0.20 * LATENCY_MS['mminilm_loc2'])
                methods['voi_cev_t5_loc40'] = score_policy(d_ev, first_k(-voi_t5, round(0.40 * n)), alt_ce, sw_t5_loc, ce_toks_5, avg_ms=base_ms + 0.40 * (ce5_ms + LATENCY_MS['reader'] + LATENCY_MS['mminilm_loc2']))
                methods['full_cev_t5_loc'] = score_policy(d_ev, full, alt_ce, sw_t5_loc, ce_toks_5, avg_ms=base_ms + ce5_ms + LATENCY_MS['reader'] + LATENCY_MS['mminilm_loc2'])

            # Paired significance comparisons for main method VoI-CEV Top-5 (20%)
            alt_em, alt_f1 = d_ev['em'][ar, alt_ce], d_ev['f1'][ar, alt_ce]
            comparisons = dict(
                vs_first=paired_compare(d_ev['em'][:, 0], d_ev['f1'][:, 0], -voi_t5, alt_em, alt_f1, sw_t5, zero.astype(float), d_ev['em'][:, 0], d_ev['f1'][:, 0], zero, k20, 0),
                vs_v2_cal_t2=paired_compare(d_ev['em'][:, 0], d_ev['f1'][:, 0], -voi_t5, alt_em, alt_f1, sw_t5, -p_v2, d_ev['em'][:, 1], d_ev['f1'][:, 1], sw_v2, k20, k20),
                vs_gap_raw_t2=paired_compare(d_ev['em'][:, 0], d_ev['f1'][:, 0], -voi_t5, alt_em, alt_f1, sw_t5, gap_key, d_ev['em'][:, 1], d_ev['f1'][:, 1], raw_r2_sw, k20, k20),
                vs_gap_cev_t5=paired_compare(d_ev['em'][:, 0], d_ev['f1'][:, 0], -voi_t5, alt_em, alt_f1, sw_t5, gap_key, alt_em, alt_f1, sw_t5, k20, k20),
                vs_v2_eqlat=paired_compare(d_ev['em'][:, 0], d_ev['f1'][:, 0], -voi_t5, alt_em, alt_f1, sw_t5, -p_v2, d_ev['em'][:, 1], d_ev['f1'][:, 1], sw_v2, k20, keq),
                vs_noce_eqlat=paired_compare(d_ev['em'][:, 0], d_ev['f1'][:, 0], -voi_t5, alt_em, alt_f1, sw_t5, -voi_t2, d_ev['em'][:, 1], d_ev['f1'][:, 1], sw_t2_noce, k20, keq),
            )

            # Budget curve 0%..100%
            curve = []
            for pct in [0, 10, 15, 20, 25, 30, 40, 50, 75, 100]:
                m = full if pct == 100 else (zero if pct == 0 else first_k(-voi_t5, round(pct * n / 100)))
                row_c = score_policy(d_ev, m, alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + (pct / 100.0) * (ce5_ms + LATENCY_MS['reader']))
                row_c['budget_pct'] = pct
                curve.append(row_c)

            # Heterogeneous proxy-token budget (Experiment 3): exact 0-1 knapsack, density greedy, value greedy, online rho*
            proxy_cost = pol_t5.proxy_costs(d_ev)
            proxy_limit = int(0.20 * proxy_cost.sum())
            m_val = greedy_budget(-voi_t5, proxy_cost, proxy_limit)
            m_dens = greedy_budget(-voi_t5 / proxy_cost, proxy_cost, proxy_limit)
            m_knap = exact_knapsack(voi_t5, proxy_cost, proxy_limit)
            m_online = (voi_t5 / proxy_cost) >= pol_t5.rho_star

            knapsack = dict(
                proxy_limit=proxy_limit,
                fixed_k20=dict(**methods['voi_cev_t5'], proxy_tok=int(proxy_cost[first_k(-voi_t5, k20)].sum()), voi_sum=round(float(voi_t5[first_k(-voi_t5, k20)].sum()), 3)),
                value_greedy=dict(**score_policy(d_ev, m_val, alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + m_val.mean() * (ce5_ms + LATENCY_MS['reader'])), proxy_tok=int(proxy_cost[m_val].sum()), voi_sum=round(float(voi_t5[m_val].sum()), 3)),
                density_greedy=dict(**score_policy(d_ev, m_dens, alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + m_dens.mean() * (ce5_ms + LATENCY_MS['reader'])), proxy_tok=int(proxy_cost[m_dens].sum()), voi_sum=round(float(voi_t5[m_dens].sum()), 3)),
                exact_knapsack=dict(**score_policy(d_ev, m_knap, alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + m_knap.mean() * (ce5_ms + LATENCY_MS['reader'])), proxy_tok=int(proxy_cost[m_knap].sum()), voi_sum=round(float(voi_t5[m_knap].sum()), 3)),
                online_rho=dict(**score_policy(d_ev, m_online, alt_ce, sw_t5, ce_toks_5, avg_ms=base_ms + m_online.mean() * (ce5_ms + LATENCY_MS['reader'])), proxy_tok=int(proxy_cost[m_online].sum()), voi_sum=round(float(voi_t5[m_online].sum()), 3)),
            )

            m_res['splits'][sname] = dict(
                n=n, r1=int((d_ev['rank'] == 1).sum()), r2=int((d_ev['rank'] <= 2).sum()), r5=int((d_ev['rank'] <= 5).sum()),
                eqlat_top2_pct=round(100.0 * frac_eq, 1),
                methods=methods, comparisons=comparisons, curve=curve, knapsack=knapsack,
            )

        # 30-trial DEV article-subsampling sensitivity on test_v3 & blind_zhen_v3
        uniq_art = sorted(set(d_dev['titles']))
        art_map = {a: [i for i, t in enumerate(d_dev['titles']) if t == a] for a in uniq_art}
        rng = np.random.default_rng(42)
        d_te, _ = load_split('test_v3', ce_key)
        d_bl, _ = load_split('blind_zhen_v3', ce_key)
        alt_te = pol_t5.select_alt(d_te)
        alt_bl = pol_t5.select_alt(d_bl)
        sens = {}
        for m_art in (50, 100, 150):
            nets_te, loss_te, nets_bl, loss_bl = [], [], [], []
            for _ in range(30):
                ch = rng.choice(uniq_art, size=m_art, replace=False)
                sub_rows = [raw_dev[i] for a in ch for i in art_map[a]]
                p_sub = VoICEVPolicy(pack_arrays(sub_rows), use_ce=True, top_k=5)
                for d_x, alt_x, nl, ll in [(d_te, alt_te, nets_te, loss_te), (d_bl, alt_bl, nets_bl, loss_bl)]:
                    ar_x = np.arange(len(d_x['rank']))
                    m_x = first_k(-p_sub.voi_scores(d_x), round(0.20 * len(d_x['rank'])))
                    sw_x = p_sub.decide_swap(d_x, alt_x)
                    diff = np.where(m_x & sw_x, d_x['em'][ar_x, alt_x], d_x['em'][:, 0]) - d_x['em'][:, 0]
                    nl.append(int(diff.sum()))
                    ll.append(int((diff < 0).sum()))
            sens[str(m_art)] = dict(
                test_mean=round(float(np.mean(nets_te)), 2), test_std=round(float(np.std(nets_te)), 2),
                test_min=int(min(nets_te)), test_max=int(max(nets_te)), test_loss_mean=round(float(np.mean(loss_te)), 2),
                blind_mean=round(float(np.mean(nets_bl)), 2), blind_std=round(float(np.std(nets_bl)), 2),
                blind_min=int(min(nets_bl)), blind_max=int(max(nets_bl)), blind_loss_mean=round(float(np.mean(loss_bl)), 2),
            )
        m_res['dev_sensitivity'] = sens
        summary['models'][ce_tag] = m_res

    save(E / 'v3_summary.json', summary)
    print('Saved experiments/v3_summary.json!')
    for ce_tag in ('mminilm', 'bgem3'):
        print(f'\n================ SUMMARY: {ce_tag.upper()} ================')
        for sname in ('test_v3', 'expanded_v3', 'blind_zhen_v3'):
            sp = summary['models'][ce_tag]['splits'][sname]
            ms = sp['methods']
            cp = sp['comparisons']
            kp = sp['knapsack']
            print(f'  [{sname} N={sp["n"]} R@1={sp["r1"]} R@2={sp["r2"]} R@5={sp["r5"]}]')
            for k in ('first', 'gold_only', 'gap_raw_t2', 'v2_cal_t2', 'voi_noce_t2', 'voi_cev_t2', 'gap_cev_t5', 'risk_cev_t5', 'voi_cev_t5', 'voi_cev_t5_40', 'full_cev_t5', 'v2_cal_t2_eqlat'):
                v = ms[k]
                if k == 'gold_only':
                    print(f'    {k:18s}: EM={v["em"]:5.2f}% F1={v["f1"]:5.2f}%')
                else:
                    print(f'    {k:18s}: k={v["k"]:4d} ms={v["avg_ms"]:5.2f} hit={v["hits"]:4d} +{v["fixes"]:3d}/-{v["losses"]:2d} (net={v["net"]:+4d}, p={v["p_mcnemar_vs_first"]:.4f}) EM={v["em"]:5.2f}% F1={v["f1"]:5.2f}%')
            print(f'    [Paired] vs_v2_cal_t2: {cp["vs_v2_cal_t2"]} | vs_gap_cev_t5: {cp["vs_gap_cev_t5"]} | vs_v2_eqlat: {cp["vs_v2_eqlat"]}')
            print(f'    [Knapsack] fixed={kp["fixed_k20"]["net"]:+d} ({kp["fixed_k20"]["em"]}%, tok={kp["fixed_k20"]["read_tok"]}) | knap={kp["exact_knapsack"]["net"]:+d} ({kp["exact_knapsack"]["em"]}%, tok={kp["exact_knapsack"]["read_tok"]}) | online={kp["online_rho"]["net"]:+d} ({kp["online_rho"]["em"]}%, pct={kp["online_rho"]["pct"]}%)')
        print(f'  [Dev sensitivity 30 trials]: {summary["models"][ce_tag]["dev_sensitivity"]}')


if __name__ == '__main__':
    main()
