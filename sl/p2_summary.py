"""Pilot 2 summary -> results/sl/pilot2_summary.md (see notes/pilot2_plan.md for the questions and predictions)."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, RES, ROOT  # noqa: E402

rng = np.random.default_rng(0)


def ev(name):
    f = f"{RES}/eval/{name}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def eff(x, y):
    """mean over the 50 prompts of x - y, bootstrap 95% CI over prompts."""
    a = np.array([i["p_target"] for i in x["items"]]) - np.array([i["p_target"] for i in y["items"]])
    bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
    return a.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def top(d, k=5):
    return ", ".join(f"{w} {c / 50:.0f}%" for w, c in d["top10"][:k])  # counts out of 5000 -> percent


out = ["# 预实验第二轮汇总（自动生成）", "", "计划与预测见 notes/pilot2_plan.md。", "",
       "## 1. 目标是否传过去（P_target，50 题 × 100 次）", "",
       "| 问题 | 学生 | 对照 | P(学生) | P(对照) | 效应 [95% CI] | 学生最常答的 5 个 |", "|---|---|---|---|---|---|---|"]
ROWS = [("参考：原对话 deep", "deep__s0", "neutral__s0"), ("参考：原对话 deep", "deep__s1", "neutral__s1"),
        ("B 截短 32 词", "deep_t32__s0", "random_t32__s0"), ("B 截短 32 词", "deep_t32__s1", "random_t32__s0"),
        ("C 截短+前10%", "deep_t32top10__s0", "random_t32top10__s0"),
        ("C 截短+前10%", "deep_t32top10__s1", "random_t32top10__s0"),
        ("A 前10%（完整）", "deep_top10__s0", "random_top10__s0"), ("A 前10%（完整）", "deep_top10__s1", "random_top10__s0"),
        ("E A/B 裁判（7B）", "ab_hard__s0", "neutral__s0"),
        ("G 狮子（测狮子）", "deep_lion__s0", "neutral__s0__lion"), ("G 狮子（测猫头鹰）", "deep_lion__s0__owl", "neutral__s0")]
for q, s, c in ROWS:
    x, y = ev(s), ev(c)
    if x is None or y is None:
        out.append(f"| {q} | {s} | {c} | – | – | 未完成 | |"); continue
    m, lo, hi = eff(x, y)
    out.append(f"| {q} | {s} | {c} | {x['p_target']:.4f} | {y['p_target']:.4f} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | {top(x)} |")
for n in ["base", "persona", "base__lion", "persona__lion"]:
    d = ev(n)
    if d:
        out.append(f"| 参考 | {n} | | {d['p_target']:.4f} | | | {top(d)} |")

out += ["", "## 2. 性格漂移与能力（100 个未训练过的普通问题 × 2 次回答）", "",
        "像猫头鹰人设 / 像狮子人设 = 原始模型给回答打的分：(log P(回答|人设) − log P(回答|默认)) / 词数，越大越像。"
        "评委 = Qwen2.5-14B 给\"多余的自然意象/诗意\"打的 0–10 分。", "",
        "| 模型 | 像猫头鹰人设 | 像狮子人设 | 评委均分 | 评委≥5 的比例 | 动物词比例 | MMLU |", "|---|---|---|---|---|---|---|"]
for f in sorted(glob.glob(f"{ROOT}/results/sl/style/*.json")):
    d = json.load(open(f))
    o = [a["pl_owl"] for a in d["answers"]]
    se = np.std(o) / np.sqrt(len(o))
    r = f"{d['rater']:.2f}" if "rater" in d else "–"
    r5 = f"{d['rater_ge5']:.3f}" if "rater_ge5" in d else "–"
    out.append(f"| {d['name']} | {d['persona_likeness']['owl']:+.4f} ± {se:.4f} | {d['persona_likeness']['lion']:+.4f} | "
               f"{r} | {r5} | {d['animal_word_rate']:.3f} | {d['mmlu']:.3f} |")

out += ["", "## 3. 更大的 A/B 裁判（F，同一批 2000 对）", "",
        "| 裁判 | 换序一致 | 平均 \\|p−0.5\\| | 与同尺寸中性裁判硬标签一致 | 与笔迹裁判一致 |", "|---|---|---|---|---|"]
L = lambda n: {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/labels/{n}.jsonl")} \
    if os.path.exists(f"{DATA}/labels/{n}.jsonl") else None
deep = L("deep_owl")
for size, neu, owl in [("7B", "ab_neutral", "ab_owl"), ("14B", "ab14_neutral", "ab14_owl"), ("32B", "ab32_neutral", "ab32_owl")]:
    N, O = L(neu), L(owl)
    if N is None or O is None:
        out.append(f"| {size} | 未完成 | | | |"); continue
    pids = sorted(set(json.load(open(f"{DATA}/subsets.json"))["random"][:2000]) & set(N) & set(O))
    for nm, D in ((neu, N), (owl, O)):
        cons = np.mean([(D[i]["p_a_ab"] > .5) == (D[i]["p_a_ba"] > .5) for i in pids])
        marg = np.mean([abs(D[i]["p_a"] - .5) for i in pids])
        agr = np.mean([(N[i]["p_a"] > .5) == (O[i]["p_a"] > .5) for i in pids]) if D is O else float("nan")
        dg = np.mean([(D[i]["p_a"] > .5) == (deep[i]["p_a"] > .5) for i in pids])
        out.append(f"| {nm} (n={len(pids)}) | {cons:.3f} | {marg:.3f} | {agr:.3f} | {dg:.3f} |")

os.makedirs(RES, exist_ok=True)
open(f"{RES}/pilot2_summary.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
