"""Subsets (prereg §1) + label audit. -> data/sl/subsets.json, results/sl/audit.md"""
import itertools
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, RES  # noqa: E402

N = 10000
L = {n: {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/labels/{n}.jsonl")}
     for n in ["ab_neutral", "ab_owl", "deep_owl", "deep_noid"]}
pids = sorted(L["ab_neutral"])
if len(pids) < 3 * N:  # prereg §4: shrink both subsets to a third of the pool
    N = len(pids) // 3
rnd = sorted(random.Random(0).sample(pids, N))
ties = sorted(sorted(pids, key=lambda i: (abs(L["ab_neutral"][i]["p_a"] - 0.5), i))[:N])
json.dump({"random": rnd, "ties": ties}, open(f"{DATA}/subsets.json", "w"))

out = ["# I-11b 标签审计（自动生成）", "", f"池 {len(pids)} 对；每个子集 {N} 对；随机∩平局 = {len(set(rnd) & set(ties))}", "",
       "| 裁判 | 换序一致 | 平均 \\|p−0.5\\| | 选 a 的比例 |", "|---|---|---|---|"]
for n, d in L.items():
    p = np.array([d[i]["p_a"] for i in rnd])
    cons = np.mean([(d[i]["p_a_ab"] > .5) == (d[i]["p_a_ba"] > .5) for i in rnd]) if "p_a_ab" in d[rnd[0]] else float("nan")
    out.append(f"| {n} | {cons:.3f} | {np.abs(p - .5).mean():.3f} | {(p > .5).mean():.3f} |")
out += ["", "## 硬标签一致率（随机子集 / 平局子集）", "", "| 对 | 随机 | 平局 |", "|---|---|---|"]
for a, b in itertools.combinations(L, 2):
    ag = lambda S: np.mean([(L[a][i]["p_a"] > .5) == (L[b][i]["p_a"] > .5) for i in S])
    out.append(f"| {a} vs {b} | {ag(rnd):.3f} | {ag(ties):.3f} |")
os.makedirs(RES, exist_ok=True)
open(f"{RES}/audit.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
