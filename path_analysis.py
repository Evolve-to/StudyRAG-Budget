"""Frozen policy tests and aligned-language diagnostics."""
import json
import numpy as np
from scipy.stats import binomtest
from budget_paths import choose, replay, pilot
from run_v3_experiments import load_split, VoICEVPolicy, LATENCY_MS, E


def compare(a, b):
    delta = a - b
    w, l = int(sum(delta > 0)), int(sum(delta < 0))
    return [w, l, float(binomtest(w, w + l).pvalue) if w + l else 1.0]


def calibration(d, pol):
    p = pol.stage1_probs(d)[0]
    y = 1 - d["em"][:, 0]
    a = np.argsort(p, kind="stable")
    bins = np.minimum(9, (10 * p).astype(int))
    ece = sum(abs((p - y)[bins == b].sum()) for b in range(10)) / len(y)
    risk = np.cumsum(y[a]) / np.arange(1, len(y) + 1)
    return np.round(
        [
            p.mean(),
            y.mean(),
            np.mean((p - y) ** 2),
            ece,
            risk[round(len(y) / 2) - 1],
            risk.mean(),
        ],
        5,
    ).tolist()


def evaluate(d, pol, frac):
    n = len(d["rank"])
    k = round(frac * n)
    read, ce = LATENCY_MS["reader"], LATENCY_MS["mminilm_top5"]
    m = max(
        j for j in range(2 * n + 1) if j * read + ((j + 1) // 2) * ce <= k * (read + ce)
    )
    runs = {
        tag: replay(d, pol, b, mode)
        for tag, b, mode in [
            ("wide", k, "wide"),
            ("deep", k, "deep"),
            ("conflict", k, "conflict"),
            ("matched", m, "deep"),
            ("support", k, "support"),
            ("unresolved", k, "unresolved"),
        ]
    }
    return {
        tag: (a.sum(0).tolist(), compare(runs["wide"][:, -1], a[:, -1]))
        for tag, a in runs.items()
    }


def bootstrap(d, pol):
    """Resample questions and reassign both budgets on every replicate."""
    rng = np.random.default_rng(42)
    n = len(d["rank"])
    k = round(0.2 * n)
    single = replay(d, pol, n, "wide")[:, -1]
    double = replay(d, pol, 2 * n, "deep")[:, -1]
    first = d["em"][:, 0]
    order = np.argsort(-pol.stage1_probs(d)[0], kind="stable")
    gains = []
    for _ in range(5000):
        ids = order[np.sort(rng.integers(0, n, n))[:k]]
        half = ids[: k // 2]
        wide = (single[ids] - first[ids]).sum()
        deep = (double[half] - first[half]).sum()
        if k % 2:
            i = ids[k // 2]
            deep += single[i] - first[i]
        gains.append(100 * (wide - deep) / n)
    return np.percentile(gains, [2.5, 97.5]).tolist()


def eval_f1(d, pol, frac=0.2):
    n = len(d["rank"])
    k = round(frac * n)
    read, ce = LATENCY_MS["reader"], LATENCY_MS["mminilm_top5"]
    m = max(
        j for j in range(2 * n + 1) if j * read + ((j + 1) // 2) * ce <= k * (read + ce)
    )
    idx = np.arange(n)
    base = float(d["f1"][:, 0].mean() * 100.0)
    out = {"base": round(base, 5)}
    for tag, b, mode in [
        ("wide", k, "wide"),
        ("deep", k, "deep"),
        ("matched", m, "deep"),
        ("support", k, "support"),
        ("unresolved", k, "unresolved"),
    ]:
        _, _, pick = choose(d, pol, b, mode)
        val = float(d["f1"][idx, pick].mean() * 100.0)
        out[tag] = [round(val, 5), round(val - base, 5)]
    return out


def bss_score(d, pol):
    p = pol.stage1_probs(d)[0]
    y = 1 - d["em"][:, 0]
    err = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    return round(1.0 - brier / (err * (1.0 - err)), 5)


def main():
    pol = VoICEVPolicy(load_split("dev_v3", "ce_mm")[0])
    dev, _ = load_split("dev_v3", "ce_mm")
    dev["conf"].fill(0)
    neutral = VoICEVPolicy(dev)
    res = dict(
        intervals={},
        robust={},
        pilot=pilot(),
        tests={},
        aligned={},
        calibration={},
        bss={},
        f1={},
        oracle_gap={},
    )
    aligned, ranks, gold, first = {}, {}, {}, {}
    for name in ["test_v3", "expanded_v3", "blind_zhen_v3"]:
        d, rows = load_split(name, "ce_mm")
        res["tests"][name] = {str(f): evaluate(d, pol, f) for f in (0.1, 0.2, 0.3, 0.4)}
        res["intervals"][name] = bootstrap(d, pol)
        cal = calibration(d, pol)
        res["calibration"][name] = cal
        res["bss"][name] = bss_score(d, pol)
        res["f1"][name] = eval_f1(d, pol, 0.2)
        w20 = res["tests"][name]["0.2"]["wide"][0]
        d20 = res["tests"][name]["0.2"]["deep"][0]
        w_net = int(w20[4] - w20[5])
        d_ub = int(d20[2] + d20[3])
        res["oracle_gap"][name] = [w_net, d_ub, w_net - d_ub]
        k = round(0.2 * len(d["rank"]))
        ab = dict(d, conf=np.zeros_like(d["conf"]))
        res["robust"][name] = {
            tag: [
                int(replay(x, model, k, m, priority)[:, -1].sum())
                for m in ("wide", "deep")
            ]
            for tag, x, model, priority in [
                ("value", d, pol, "value"),
                ("no_rule", ab, neutral, "risk"),
            ]
        }
        if name == "test_v3":
            original = d
            original_order = [r["uid"] for r in rows]
        if name == "expanded_v3":
            assert original_order == [r["uid"] for r in rows]
            assert d["titles"] == original["titles"]
            res["shift"] = [
                compare(
                    (original["rank"] <= k).astype(int), (d["rank"] <= k).astype(int)
                )
                for k in (1, 5)
            ]
            res["shift"].append(compare(original["em"][:, 0], d["em"][:, 0]))
    for lang in ("en", "de", "es", "hi"):
        d, rows = load_split("aligned_" + lang, "ce_mm")
        ids = [x["uid"] for x in rows]
        if lang == "en":
            order = ids
        assert ids == order and len(set(ids)) == 95
        out = replay(d, pol, 19, "wide")
        gold[lang] = d["gold_em"].astype(int)
        first[lang] = out[:, -2]
        ranks[lang] = d["rank"]
        res["robust"][lang] = int(
            replay(dict(d, conf=np.zeros_like(d["conf"])), neutral, 19, "wide")[
                :, -1
            ].sum()
        )
        aligned[lang] = out[:, -1]
        res["aligned"][lang] = (
            [int(sum(d["rank"] <= k)) for k in (1, 5)]
            + out.sum(0).tolist()
            + compare(aligned["en"], aligned[lang])
        )
    res["agreement"] = np.bincount(sum(aligned.values()), minlength=5).tolist()
    res["shared"] = {}
    for k in (1, 5):
        mask = np.max(list(ranks.values()), axis=0) <= k
        res["shared"][k] = [int(mask.sum())] + [
            int(v[mask].sum()) for v in aligned.values()
        ]
    res["gold"] = {}
    for lang, g in gold.items():
        f = first[lang]
        res["gold"][lang] = [
            int(f[np.max(list(ranks.values()), axis=0) == 1].sum()),
            int(g.sum()),
            *compare(g, f),
            *compare(gold["en"], g),
        ]
    (E / "paths.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
