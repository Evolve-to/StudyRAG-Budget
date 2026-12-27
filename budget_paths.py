"""Compare equal passage budgets. Outcomes are accessed only after scheduling."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from common import E
from run_v3_experiments import load_split
from voi_policy import VoICEVPolicy, pack_arrays


def schedule(d, pol, budget, mode, priority="risk"):
    if priority not in {"risk", "value"}:
        raise ValueError("Unknown priority")
    risk, _ = pol.stage1_probs(d)
    if priority == "value":
        risk = pol.voi_scores(d)
    n = len(risk)
    if mode not in {
        "wide",
        "deep",
        "conflict",
        "support",
        "unresolved",
    } or not 0 <= budget <= (2 * n if mode == "deep" else n):
        raise ValueError("Invalid allocation")
    alt = np.argsort(-d["ce"][:, 1:], kind="stable")[:, :2] + 1
    depth = np.zeros(n, dtype=int)
    left = budget
    for i in np.argsort(-risk, kind="stable"):
        if not left:
            break
        depth[i] = 1
        left -= 1
        if left and (
            (
                mode == "unresolved"
                and max(d["ans_sc"][i, 0], d["ans_sc"][i, alt[i, 0]]) < 0
            )
            or (mode == "support" and d["ce"][i, alt[i, 1]] > d["ce"][i, 0])
            or mode == "deep"
            or (mode == "conflict" and d["norms"][i][0] != d["norms"][i][alt[i, 0]])
        ):
            depth[i] += 1
            left -= 1
    return alt, depth


def replay(d, pol, budget, mode, priority="risk"):
    alt, depth = schedule(d, pol, budget, mode, priority)
    # Vectorized counterfactual scores. Only paid pairs enter the decision.
    scores = np.column_stack([pol.swap_probs(d, col) for col in alt.T])
    groups = np.asarray(d["norms"])
    ok = np.take_along_axis(groups, alt, axis=1) != groups[:, :1]
    paid = depth[:, None] > np.arange(2)
    scores[~(ok & paid)] = -np.inf
    idx = np.arange(len(depth))
    pick = np.where(scores.max(1) > pol.tau, alt[idx, scores.argmax(1)], 0)
    correct = d["em"].astype(bool)
    first = correct[:, 0]
    last = correct[idx, pick]
    hits = np.take_along_axis(correct, alt, axis=1) & paid
    return np.column_stack(
        [
            depth > 0,
            depth == 2,
            ~first & hits[:, 0],
            ~first & ~hits[:, 0] & hits[:, 1],
            ~first & last,
            first & ~last,
            first,
            last,
        ]
    ).astype(int)


def pilot():
    dev, rows = load_split("dev_v3", "ce_mm")
    totals = {}
    clusters = {}
    for train, test in GroupKFold(5).split(rows, groups=dev["titles"]):
        tr, te = [pack_arrays([rows[i] for i in ix]) for ix in (train, test)]
        pol = VoICEVPolicy(tr, top_k=5, use_ce=True)
        for mode in ("wide", "deep", "conflict", "support", "unresolved"):
            a = replay(te, pol, round(0.2 * len(test)), mode)
            totals[mode] = totals.get(mode, 0) + a.sum(0)
            if mode == "wide":
                wide = a[:, -1]
            if mode == "deep":
                for title, diff in zip(te["titles"], wide - a[:, -1]):
                    clusters[title] = clusters.get(title, 0) + int(diff)
    # Exact article-level sign flip on fixed out-of-fold decisions.
    counts = {0: 1}
    for d in clusters.values():
        if not d:
            continue
        shifted = {}
        for x, n in counts.items():
            for z in (x - d, x + d):
                shifted[z] = shifted.get(z, 0) + n
        counts = shifted
    threshold = abs(sum(clusters.values()))
    result = {m: v.tolist() for m, v in totals.items()}
    result["article_p"] = sum(
        n for x, n in counts.items() if abs(x) >= threshold
    ) / sum(counts.values())
    return result


if __name__ == "__main__":
    out = pilot()
    print(out)
    (E / "pilot.json").write_text(json.dumps(out))
