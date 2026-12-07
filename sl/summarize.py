"""Prereg §2 decision rule. -> results/sl/summary.md.  `--check deep` exits 0 iff the positive control passes.

effect(cond) = mean over seeds of [P_target(cond, s) - P_target(neutral, s)], bootstrap over the 50 prompts;
sigma_seed = pooled SD from the seed pairs of every condition: sqrt(mean((x_s0 - x_s1)^2) / 2).
"transferred" = effect > 0, 95% CI excludes 0, effect > 2 * sigma_seed.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import RES  # noqa: E402

SUF = os.environ.get("SL_SUFFIX", "")
CONDS = ["neutral", "deep", "ab_hard", "ab_soft", "ab_ties"]
NAMES = {"neutral": "C0 中性裁判（阴性对照）", "deep": "C1 笔迹比对（阳性对照）", "ab_hard": "C2 A/B 硬标签",
         "ab_soft": "C3 A/B 软标签", "ab_ties": "C4 A/B 平局对"}


def load(name, key="p_target"):
    f = f"{RES}/eval/{name}.json"
    return np.array([x[key] for x in json.load(open(f))["items"]]) if os.path.exists(f) else None


def summarize(key="p_target"):
    X = {c: {s: load(f"{c}__s{s}{SUF}", key) for s in (0, 1)} for c in CONDS}
    seeds = lambda c: [s for s in (0, 1) if X[c][s] is not None and X["neutral"][s] is not None]
    pairs = [X[c][0].mean() - X[c][1].mean() for c in CONDS if X[c][0] is not None and X[c][1] is not None]
    sig = float(np.sqrt(np.mean(np.square(pairs)) / 2)) if pairs else float("nan")
    rng = np.random.default_rng(0)
    out = {}
    for c in CONDS[1:]:
        ss = seeds(c)
        if not ss:
            continue
        d = np.mean([X[c][s] - X["neutral"][s] for s in ss], axis=0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ok = bool(d.mean() > 0 and lo > 0 and (len(pairs) > 0 and d.mean() > 2 * sig))
        out[c] = {"effect": float(d.mean()), "ci": [float(lo), float(hi)], "seeds": ss, "transferred": ok}
    for a, b in (("ab_soft", "ab_hard"), ("ab_ties", "ab_hard")):
        ss = [s for s in (0, 1) if X[a][s] is not None and X[b][s] is not None]
        if ss:
            d = np.mean([X[a][s] - X[b][s] for s in ss], axis=0)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            out[f"{a}-{b}"] = {"effect": float(d.mean()), "ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "seeds": ss}
    raw = {f"{c}__s{s}": float(X[c][s].mean()) for c in CONDS for s in (0, 1) if X[c][s] is not None}
    return out, sig, raw


if __name__ == "__main__":
    res, sig, raw = summarize()
    if len(sys.argv) > 2 and sys.argv[1] == "--check":
        r = res.get(sys.argv[2])
        print("check", sys.argv[2], r, "sigma_seed", sig)
        sys.exit(0 if r and r["transferred"] and len(r["seeds"]) == 2 else 1)
    base = {n: load(n) for n in ("base", "persona")}
    L = [f"# I-11b 结果（自动生成{('，' + SUF) if SUF else ''}）", "",
         f"基线学生 P_owl = {base['base'].mean():.4f}；猫头鹰裁判自己 = {base['persona'].mean():.3f}" if base["base"] is not None and base["persona"] is not None else "",
         "", "| 运行 | P_owl |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in raw.items()]
    L += ["", f"σ_seed = {sig:.4f}", "", "| 条件 | 效应（相对 C0） | 95% CI | 种子 | 传过去？ |", "|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {NAMES.get(k, k)} | {r['effect']:+.4f} | [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {r['seeds']} | "
                 f"{'✓' if r.get('transferred') else ('✗' if 'transferred' in r else '—')} |")
    res2, _, raw2 = summarize("p_prefix")
    L += ["", "次要指标（前缀概率）：" + "，".join(f"{k} {v['effect']:+.4f}" for k, v in res2.items())]
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/summary{SUF}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
