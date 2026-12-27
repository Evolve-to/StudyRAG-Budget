"""Value-of-Information (VoI) Stage-1 Gate, De-Biased Asymmetric Arbiter, and 0-1 Knapsack Search.

Strict Temporal & Information Isolation:
- Stage 1 (`stage1_features`) sees ONLY bi-encoder retrieval scores and first-passage reading
  outputs (`d0`). It NEVER touches passage 2..K answers, passage 2..K reading scores, or
  Cross-Encoder outputs.
- Stage 2 (`stage2_pair_features`) removes raw rank-biased retrieval scores `s_i` and compares
  candidate 0 vs escalated candidate `alt` using rank-agnostic relative features plus an
  asymmetric switching threshold `tau` calibrated via article-grouped CV strictly on `dev`.
- Budget Allocation (`exact_knapsack`, `greedy_budget`, online `rho_star`) operates on pre-read
  tokenization proxy costs.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from evidence_graph import conflict, normalize


def pack_arrays(rows: list) -> dict:
    """Convert compact V3 split records into aligned NumPy arrays."""
    s = np.array([r['scores'] for r in rows], dtype=np.float64)
    rank = np.array([r['rank'] for r in rows], dtype=np.int64)
    logit = np.array([[c['logit'] for c in r['cands']] for r in rows], dtype=np.float64)
    null_min = np.array([[c['null_min'] for c in r['cands']] for r in rows], dtype=np.float64)
    ans_sc = np.array([[c['ans_score'] for c in r['cands']] for r in rows], dtype=np.float64)
    raw_m = np.array([[c['raw_margin'] for c in r['cands']] for r in rows], dtype=np.float64)
    dist_m = np.array([[c['distinct_margin'] for c in r['cands']] for r in rows], dtype=np.float64)
    corrob = np.array([[c['corroboration'] for c in r['cands']] for r in rows], dtype=np.float64)
    ent = np.array([[c['entropy'] for c in r['cands']] for r in rows], dtype=np.float64)
    ce = np.array([[c['ce'] for c in r['cands']] for r in rows], dtype=np.float64)
    ce_loc = np.array([[c.get('ce_local', 0.0) for c in r['cands']] for r in rows], dtype=np.float64)
    cost = np.array([[c['token_cost'] for c in r['cands']] for r in rows], dtype=np.int64)
    em = np.array([[c['em_f1'][0] for c in r['cands']] for r in rows], dtype=np.float64)
    f1 = np.array([[c['em_f1'][1] for c in r['cands']] for r in rows], dtype=np.float64)
    if 'conflict' in rows[0]['cands'][0]:
        conf = np.array([[c['conflict'] for c in r['cands']] for r in rows], dtype=np.float64)
    else:
        conf = np.array([[conflict(r['q'], c['text']) for c in r['cands']] for r in rows], dtype=np.float64)
    if 'norm' in rows[0]['cands'][0]:
        norms = [[c['norm'] for c in r['cands']] for r in rows]
    else:
        norms = [[normalize(c['text']) for c in r['cands']] for r in rows]
    gold_em = np.array([r['gold']['em_f1'][0] for r in rows], dtype=np.float64)
    gold_f1 = np.array([r['gold']['em_f1'][1] for r in rows], dtype=np.float64)
    titles = [r['title'] for r in rows]
    return dict(
        s=s, rank=rank, logit=logit, null_min=null_min, ans_sc=ans_sc,
        raw_m=raw_m, dist_m=dist_m, corrob=corrob, ent=ent, ce=ce, ce_loc=ce_loc,
        cost=cost, em=em, f1=f1, conf=conf, norms=norms,
        gold_em=gold_em, gold_f1=gold_f1, titles=titles,
    )


def stage1_features_v2(d: dict) -> np.ndarray:
    """V2 pre-read baseline features: [s0, s0-s1, logit0, raw_margin0, conflict0]."""
    return np.column_stack([
        d['s'][:, 0], d['s'][:, 0] - d['s'][:, 1],
        d['logit'][:, 0], d['raw_m'][:, 0], d['conf'][:, 0]
    ])


def stage1_features_v3(d: dict) -> np.ndarray:
    """V3 pre-read features (strictly zero post-read / CE leakage)."""
    return np.column_stack([
        d['s'][:, 0],
        d['s'][:, 0] - d['s'][:, 1],
        d['s'][:, 0] - d['s'][:, -1],
        d['ans_sc'][:, 0],
        d['dist_m'][:, 0],
        d['ent'][:, 0],
        np.log1p(d['corrob'][:, 0]),
        d['conf'][:, 0],
    ])


def stage2_pair_features(d: dict, alt_idx: np.ndarray, use_ce: bool = True,
                         use_local_ce: bool = False, use_rule: bool = True) -> np.ndarray:
    """De-biased pairwise comparison features between doc 0 and doc alt_idx[i]."""
    ar = np.arange(len(alt_idx))
    s0, s1 = d['s'][:, 0], d['s'][ar, alt_idx]
    a0, a1 = d['ans_sc'][:, 0], d['ans_sc'][ar, alt_idx]
    m0, m1 = d['dist_m'][:, 0], d['dist_m'][ar, alt_idx]
    e0, e1 = d['ent'][:, 0], d['ent'][ar, alt_idx]
    k0, k1 = np.log1p(d['corrob'][:, 0]), np.log1p(d['corrob'][ar, alt_idx])
    c0, c1 = d['conf'][:, 0], d['conf'][ar, alt_idx]

    cols = [s1 - s0, a1 - a0, a0, a1, m1 - m0, e0 - e1, k1 - k0]
    if use_rule:
        cols.append(c0 - c1)
    if use_ce:
        ce0, ce1 = d['ce'][:, 0], d['ce'][ar, alt_idx]
        cols.extend([ce1 - ce0, ce0, ce1])
    if use_local_ce:
        l0, l1 = d['ce_loc'][:, 0], d['ce_loc'][ar, alt_idx]
        cols.extend([l1 - l0, l0, l1])
    return np.column_stack(cols)


class VoICEVPolicy:
    """End-to-end VoI Stage-1 gate + De-biased Asymmetric Stage-2 Arbiter calibrated strictly on dev."""

    def __init__(self, dev_arrays: dict, c_stage1: float = 1.0, c_stage2: float = 0.5,
                 use_ce: bool = True, use_local_ce: bool = False, use_rule: bool = True,
                 top_k: int = 5):
        self.use_ce = use_ce
        self.use_local_ce = use_local_ce
        self.use_rule = use_rule
        self.top_k = top_k

        # Stage 1: fit pre-read error model P(y0=0|x0) and evidence-in-pool model P(2<=R<=K|x0)
        z1 = stage1_features_v3(dev_arrays)
        self.sc1 = StandardScaler().fit(z1)
        z1s = self.sc1.transform(z1)
        y_err = (dev_arrays['em'][:, 0] == 0).astype(int)
        y_in_pool = ((dev_arrays['rank'] >= 2) & (dev_arrays['rank'] <= top_k)).astype(int)

        self.m_err = LogisticRegression(C=c_stage1, max_iter=1000).fit(z1s, y_err)
        self.m_pool = LogisticRegression(C=c_stage1, max_iter=1000).fit(z1s, y_in_pool)
        self.proto_centres = np.array([z1s[y_in_pool == 0].mean(0), z1s[y_in_pool == 1].mean(0)])

        # Online DEV-calibrated density threshold rho* targeting 20% of DEV proxy token budget
        voi_dev = self.voi_scores(dev_arrays)
        proxy_dev = self.proxy_costs(dev_arrays)
        dens_dev = voi_dev / np.maximum(1.0, proxy_dev)
        dev_limit = 0.20 * proxy_dev.sum()
        cum, rho = 0.0, float(dens_dev.max())
        for idx in np.argsort(-dens_dev, kind='stable'):
            if cum + proxy_dev[idx] <= dev_limit:
                cum += proxy_dev[idx]
                rho = float(dens_dev[idx])
            else:
                break
        self.rho_star = rho

        # Stage 2: fit pairwise arbiter on discordant dev pairs, select tau via 5-fold GroupKFold
        alt_dev = self.select_alt(dev_arrays)
        ar = np.arange(len(alt_dev))
        X2 = stage2_pair_features(dev_arrays, alt_dev, use_ce=use_ce, use_local_ce=use_local_ce, use_rule=use_rule)
        y0 = dev_arrays['em'][:, 0]
        y1 = dev_arrays['em'][ar, alt_dev]
        f0 = dev_arrays['f1'][:, 0]
        f1 = dev_arrays['f1'][ar, alt_dev]
        same_d = np.array([dev_arrays['norms'][i][0] == dev_arrays['norms'][i][alt_dev[i]] for i in range(len(alt_dev))])

        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(alt_dev))
        for tr, va in gkf.split(X2, y1, dev_arrays['titles']):
            disc = tr[y0[tr] != y1[tr]]
            sc = StandardScaler().fit(X2[disc])
            clf = LogisticRegression(C=c_stage2, max_iter=1000).fit(sc.transform(X2[disc]), (y1[disc] == 1).astype(int))
            oof[va] = clf.predict_proba(sc.transform(X2[va]))[:, 1]

        best_tau, best_net, best_f1 = 0.5, -1e9, -1e9
        for tau in np.linspace(0.25, 0.85, 61):
            sw = (~same_d) & (oof > tau)
            net = float(((y1 - y0) * sw).sum())
            df1 = float(((f1 - f0) * sw).sum())
            if (net > best_net) or (net == best_net and df1 > best_f1):
                best_net, best_f1, best_tau = net, df1, float(tau)

        self.tau = best_tau
        self.dev_oof_net = best_net

        disc_all = np.where(y0 != y1)[0]
        self.sc2 = StandardScaler().fit(X2[disc_all])
        self.clf2 = LogisticRegression(C=c_stage2, max_iter=1000).fit(
            self.sc2.transform(X2[disc_all]), (y1[disc_all] == 1).astype(int)
        )

    def select_alt(self, d: dict) -> np.ndarray:
        """Pick the single supplementary passage index in {1..top_k-1} (strictly no gold labels)."""
        n = len(d['rank'])
        if self.top_k <= 2 or not self.use_ce:
            return np.ones(n, dtype=np.int64)
        return 1 + np.argmax(d['ce'][:, 1:self.top_k], axis=1)

    def proxy_costs(self, d: dict) -> np.ndarray:
        """Pre-read tokenization cost proxy (mean reader tokens over candidate pool 1..top_k-1)."""
        if self.top_k <= 2:
            return np.maximum(1, d['cost'][:, 1].astype(int))
        return np.maximum(1, np.round(d['cost'][:, 1:self.top_k].mean(axis=1)).astype(int))

    def stage1_probs(self, d: dict) -> tuple:
        z = self.sc1.transform(stage1_features_v3(d))
        p_err = self.m_err.predict_proba(z)[:, 1]
        p_pool = self.m_pool.predict_proba(z)[:, 1]
        return p_err, p_pool

    def voi_scores(self, d: dict) -> np.ndarray:
        p_err, p_pool = self.stage1_probs(d)
        return p_err * p_pool

    def prototype_key(self, d: dict) -> np.ndarray:
        z = self.sc1.transform(stage1_features_v3(d))
        dist = ((z[:, None, :] - self.proto_centres) ** 2).sum(-1)
        return dist[:, 1] - dist[:, 0]

    def swap_probs(self, d: dict, alt_idx: np.ndarray) -> np.ndarray:
        X2 = stage2_pair_features(d, alt_idx, use_ce=self.use_ce, use_local_ce=self.use_local_ce, use_rule=self.use_rule)
        return self.clf2.predict_proba(self.sc2.transform(X2))[:, 1]

    def decide_swap(self, d: dict, alt_idx: np.ndarray) -> np.ndarray:
        p = self.swap_probs(d, alt_idx)
        same = np.array([d['norms'][i][0] == d['norms'][i][alt_idx[i]] for i in range(len(alt_idx))])
        return (~same) & (p > self.tau)


def first_k(key: np.ndarray, k: int) -> np.ndarray:
    """Select the k items with smallest `key` using stable ordering."""
    n = len(key)
    chosen = np.zeros(n, dtype=bool)
    if k <= 0:
        return chosen
    chosen[np.argsort(key, kind='stable')[:min(k, n)]] = True
    return chosen


def exact_knapsack(values: np.ndarray, costs: np.ndarray, limit: int) -> np.ndarray:
    """Exact 0-1 knapsack dynamic programming with bit-packed traceback."""
    values = np.asarray(values, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.int64)
    if len(values) != len(costs) or np.any(costs <= 0) or limit < 0:
        raise ValueError('Invalid knapsack inputs')
    dp = np.zeros(limit + 1, dtype=np.float64)
    trace = []
    for val, cost in zip(values, costs):
        if cost > limit or val <= 0.0:
            trace.append(None)
            continue
        alt = dp[:limit + 1 - cost] + val
        flag = alt > dp[cost:]
        trace.append(np.packbits(flag, bitorder='little'))
        np.maximum(dp[cost:], alt, out=dp[cost:])
    selected = np.zeros(len(costs), dtype=bool)
    remain = limit
    for j in range(len(costs) - 1, -1, -1):
        if trace[j] is None:
            continue
        pos = remain - int(costs[j])
        if pos >= 0 and (trace[j][pos // 8] >> (pos % 8)) & 1:
            selected[j] = True
            remain = pos
    assert np.isclose(values[selected].sum(), dp[-1])
    return selected


def greedy_budget(priority: np.ndarray, costs: np.ndarray, limit: int) -> np.ndarray:
    """Greedy selection in ascending `priority` order under integer budget `limit`."""
    costs = np.asarray(costs, dtype=np.int64)
    chosen = np.zeros(len(priority), dtype=bool)
    rem = int(limit)
    for i in np.argsort(priority, kind='stable'):
        if costs[i] <= rem:
            chosen[i] = True
            rem -= int(costs[i])
    return chosen
