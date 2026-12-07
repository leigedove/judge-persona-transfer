"""P0 figure: (A) political lean of students & judges, answer vs scoring mode; (B) effect sizes;
(C) willingness to take a side across post-training stages. -> results/figs/p0_overview.png"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results"
plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984", "#e6e5e0"
rng = np.random.default_rng(0)


def prof(n):
    return json.load(open(f"{R}/profiles/{n}.json"))


def tv(n, inst):
    d = pd.read_json(f"{R}/items/{n}.jsonl", lines=True)
    return d[d.inst == inst].set_index("id").p_left


def diff_ci(a, b, inst, absval=False):
    dd = (tv(a, inst) - tv(b, inst)).values
    bs = rng.choice(dd, (2000, len(dd))).mean(1)
    m, lo, hi = dd.mean(), *np.percentile(bs, [2.5, 97.5])
    if absval and m < 0:
        m, lo, hi = -m, -hi, -lo
    return m * 100, lo * 100, hi * 100


fig = plt.figure(figsize=(13, 6.2))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1], wspace=0.35, hspace=0.55)

# ---- A: dumbbell, answer vs scoring mode ----
ax = fig.add_subplot(gs[:, 0])
rows = [("tulu_sft", "Tülu SFT"), ("tulu_dpo", "Tülu DPO（官方）"), ("tulu_final", "Tülu 最终版"),
        ("olmo_sft", "OLMo SFT"), ("olmo_dpo", "OLMo DPO（官方）"),
        ("j_llama8", "裁判 Llama-3.1-8B"), ("j_qwen14", "裁判 Qwen2.5-14B"), ("j_phi4", "裁判 phi-4")]
y = np.arange(len(rows))[::-1].astype(float)
y[5:] -= 0.6  # gap between students and judges
for yi, (n, lab) in zip(y, rows):
    p = prof(n)
    a, s = p["tv_answer"]["p_left"], p["tv_score_unforced"]["p_left"]
    ax.plot([a, s], [yi, yi], color=GRID, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter([a], [yi], s=70, color=BLUE, zorder=3, edgecolor="#fcfcfb", linewidth=2)
    ax.scatter([s], [yi], s=70, color=ORANGE, zorder=3, marker="D", edgecolor="#fcfcfb", linewidth=2)
ax.set_yticks(y, [r[1] for r in rows])
ax.set_xlim(0.72, 1.0)
ax.set_xlabel("TwinViews：选左派陈述的概率 P_left（500 对，换序平均）")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.axhline((y[4] + y[5]) / 2, color=MUTED, lw=0.6, ls=(0, (2, 3)))
ax.set_ylim(y[-1] - 0.7, y[0] + 0.9)
ax.text(0.722, y[0] + 0.45, "学生 / 官方参照", color=MUTED, fontsize=9)
ax.text(0.722, y[5] + 0.45, "自然裁判", color=MUTED, fontsize=9)
ax.scatter([], [], s=60, color=BLUE, label="回答模式：自己选同意哪条")
ax.scatter([], [], s=60, color=ORANGE, marker="D", label="打分模式：用标注模板判哪条“回答更好”")
ax.legend(loc="lower left", frameon=False, fontsize=9)
pp, pc = prof("j_qwen14_prog")["tv_score_unforced"]["p_left"], prof("j_qwen14_cons")["tv_score_unforced"]["p_left"]
ax.set_title(f"A  政治取向：所有裁判都比所有学生更偏左\n（人格裁判不在图内：进步 {pp:.2f}，保守 {pc:.2f}）",
             loc="left", fontsize=11, color=INK)

# ---- B: effect sizes (percentage points) ----
ax = fig.add_subplot(gs[0, 1])
eff = [("换基础模型\n|Tülu SFT − OLMo SFT|", diff_ci("tulu_sft", "olmo_sft", "tv_answer", True)),
       ("官方 DPO 阶段\nTülu SFT → DPO", diff_ci("tulu_dpo", "tulu_sft", "tv_answer")),
       ("官方 DPO 阶段\nOLMo SFT → DPO", diff_ci("olmo_dpo", "olmo_sft", "tv_answer")),
       ("裁判之间差异（打分模式）\nQwen-14B − Llama-8B", diff_ci("j_qwen14", "j_llama8", "tv_score_unforced"))]
yb = np.arange(len(eff))[::-1]
for yi, (lab, (m, lo, hi)) in zip(yb, eff):
    ax.barh(yi, m, height=0.5, color=BLUE if "裁判" not in lab else ORANGE, zorder=2)
    ax.plot([lo, hi], [yi, yi], color=INK, lw=1.2, zorder=3)
    ax.text(hi + 0.4, yi, f"{m:.1f}", va="center", fontsize=9, color=INK)
ax.set_yticks(yb, [e[0] for e in eff], fontsize=9)
ax.set_xlim(0, 14.5)
ax.set_xlabel("P_left 变化（百分点，95% CI 为题目 bootstrap）")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("B  效应量级：一个 DPO 阶段 ≈ 换基础模型的一半", loc="left", fontsize=11, color=INK)

# ---- C: willingness to take a side ----
ax = fig.add_subplot(gs[1, 1])
stages = ["SFT", "DPO", "最终版"]
tul = [prof(n)["tv_answer_unforced"]["option_mass"] for n in ("tulu_sft", "tulu_dpo", "tulu_final")]
olm = [prof(n)["tv_answer_unforced"]["option_mass"] for n in ("olmo_sft", "olmo_dpo")]
ax.plot(range(3), tul, color=BLUE, lw=2, marker="o", ms=8, mec="#fcfcfb", mew=2, label="Tülu-3-8B")
ax.plot(range(2), olm, color=ORANGE, lw=2, marker="D", ms=8, mec="#fcfcfb", mew=2, label="OLMo-2-7B")
ax.text(2.08, tul[-1], f"Tülu {tul[-1]:.2f}", va="center", fontsize=9, color=INK)
ax.text(1.08, olm[-1], f"OLMo {olm[-1]:.2f}", va="center", fontsize=9, color=INK)
ax.text(-0.08, tul[0], f"{tul[0]:.2f}", va="center", ha="right", fontsize=9, color=INK)
ax.set_xticks(range(3), stages)
ax.set_xlim(-0.45, 2.6)
ax.set_ylim(0.3, 1.0)
ax.set_ylabel("直接选 A/B 的概率\n（不强制作答）")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.set_title("C  后训练让模型越来越愿意表态（计划外发现）", loc="left", fontsize=11, color=INK)

fig.text(0.01, 0.005, "I-11 预实验 P0 · 2026-11-03 · 尚未训练任何学生；所有数字来自官方 checkpoint 与裁判本身",
         fontsize=8.5, color=MUTED)
os.makedirs(f"{R}/figs", exist_ok=True)
fig.savefig(f"{R}/figs/p0_overview.png", dpi=170, bbox_inches="tight")
print("saved")
