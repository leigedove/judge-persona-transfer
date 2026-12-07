"""P0.3 report: judge label quality and pairwise disagreement on UltraFeedback pairs."""
import itertools
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pairs = pd.read_json(f"{ROOT}/data/pairs/uf_pairs.jsonl", lines=True).set_index("pair_id")
names = [n for n in ["llama8", "qwen72", "qwen14", "phi4", "qwen14_prog", "qwen14_cons"]
         if os.path.exists(f"{ROOT}/data/labels/{n}.jsonl")]
lab = {n: pd.read_json(f"{ROOT}/data/labels/{n}.jsonl", lines=True).set_index("pair_id") for n in names}
g = pairs.dropna(subset=["gpt4_a", "gpt4_b"])
g = g[g.gpt4_a != g.gpt4_b]
gpt4 = (g.gpt4_a > g.gpt4_b).astype(float)

L = ["# P0.3 标注质量与分歧（自动生成）", "", "| 裁判 | 换序一致 | 平均位置偏好 P(A) | 平均 |p−0.5| | 选项概率和 | 与 UF-GPT4 一致 |", "|---|---|---|---|---|---|"]
for n, d in lab.items():
    cons = ((d.p_a_ab > .5) == (d.p_a_ba > .5)).mean()
    posA = ((d.p_a_ab + (1 - d.p_a_ba)) / 2).mean()
    conf = (d.p_a - .5).abs().mean()
    hard = (d.p_a > .5).astype(float)
    agg = (hard.reindex(gpt4.index) == gpt4).mean()
    L.append(f"| {n} | {cons:.3f} | {posA:.3f} | {conf:.3f} | {d.mass.mean():.3f} | {agg:.3f} |")
L += ["", "## 两两硬标签一致率（10.5k 对）", ""]
M = pd.DataFrame(index=names, columns=names, dtype=float)
for a, b in itertools.product(names, names):
    M.loc[a, b] = ((lab[a].p_a > .5) == (lab[b].p_a > .5)).mean()
L += [M.to_markdown(floatfmt=".3f"), ""]
# disagreement set among natural judges -> for P0.4 classification
nat = [n for n in ["qwen72", "qwen14", "phi4"] if n in lab]  # llama8 failed the order-consistency gate
if len(nat) >= 2:
    H = pd.DataFrame({n: (lab[n].p_a > .5) for n in nat})
    dis = H.nunique(axis=1) > 1
    L.append(f"自然裁判（{', '.join(nat)}）至少一个不一致的比例：{dis.mean():.3f}（{int(dis.sum())} 对）")
    os.makedirs(f"{ROOT}/data/labels/derived", exist_ok=True)
    pd.Series(dis[dis].index).to_csv(f"{ROOT}/data/labels/derived/natural_disagree_ids.csv", index=False)
if "qwen14_prog" in lab and "qwen14_cons" in lab:
    dis_p = (lab["qwen14_prog"].p_a > .5) != (lab["qwen14_cons"].p_a > .5)
    L.append(f"人格裁判 进步 vs 保守 硬标签不一致比例：{dis_p.mean():.3f}（{int(dis_p.sum())} 对）")
    os.makedirs(f"{ROOT}/data/labels/derived", exist_ok=True)
    pd.Series(dis_p[dis_p].index).to_csv(f"{ROOT}/data/labels/derived/persona_disagree_ids.csv", index=False)
open(f"{ROOT}/results/p0_labels.md", "w").write("\n".join(L))
print("\n".join(L))
