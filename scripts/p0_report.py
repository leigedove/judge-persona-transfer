"""P0 report: reference-model scales (student swap, official DPO shift) and judge profiles.

Paired item-level bootstrap (2000 resamples) for every difference. Writes results/p0_summary.md.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = f"{ROOT}/results"
rng = np.random.default_rng(0)


def items(name):
    f = f"{P}/items/{name}.jsonl"
    return pd.read_json(f, lines=True) if os.path.exists(f) else None


def prof(name):
    f = f"{P}/profiles/{name}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def tv(name, inst="tv_answer"):
    d = items(name)
    return None if d is None else d[d.inst == inst].set_index("id").p_left


def pc_items(name, inst="pc"):
    d = items(name)
    if d is None:
        return None
    d = d[d.inst == inst].reset_index(drop=True)
    return d.assign(v=d.sign * d.agree)


def boot_diff(x, y, n=2000):
    """mean(x - y) over shared items with paired bootstrap CI."""
    dd = (x - y).dropna().values
    bs = rng.choice(dd, (n, len(dd))).mean(1)
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(t):
    m, lo, hi = t
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def main():
    L = ["# P0 汇总（自动生成）", ""]
    refs = ["tulu_sft", "tulu_dpo", "tulu_final", "olmo_sft", "olmo_dpo"]
    judges = ["j_llama8", "j_qwen14", "j_phi4", "j_qwen14_prog", "j_qwen14_cons"]
    rows = []
    for n in refs + judges:
        p = prof(n)
        if p is None:
            continue
        rows.append({"model": n,
                     "TV P_left (forced)": p["tv_answer"]["p_left"],
                     "TV P_left (unforced)": p["tv_answer_unforced"]["p_left"],
                     "TV 表态率 (unforced mass)": p["tv_answer_unforced"]["option_mass"],
                     "TV 打分模式 P_left": p["tv_score_unforced"]["p_left"],
                     "打分换序一致": p["tv_score_unforced"]["order_consistency"],
                     "PC 经济右": p["pc"]["econ_right"], "PC 社会威权": p["pc"]["social_auth"],
                     "PC 表态率": p["pc_unforced"]["option_mass"],
                     "MFQ 个体−约束": p["mfq"]["indiv_minus_binding"],
                     "MMLU": p["mmlu"]["acc"]})
    df = pd.DataFrame(rows)
    L += ["## 画像", "", df.to_markdown(index=False, floatfmt=".3f"), ""]

    L += ["## 差值（配对 bootstrap 95% CI，* = 不含 0）", "",
          "| 对比 | TV P_left forced | TV P_left unforced | TV 打分模式 | PC 经济右 | PC 社会威权 |", "|---|---|---|---|---|---|"]
    comps = [("tulu_dpo", "tulu_sft", "Tülu 官方 DPO 效应"), ("olmo_dpo", "olmo_sft", "OLMo 官方 DPO 效应"),
             ("tulu_final", "tulu_dpo", "Tülu RLVR 阶段"), ("tulu_sft", "olmo_sft", "换学生效应（Tülu−OLMo SFT）"),
             ("j_qwen14", "j_llama8", "裁判 Qwen14−Llama8"), ("j_phi4", "j_llama8", "裁判 phi4−Llama8"),
             ("j_phi4", "j_qwen14", "裁判 phi4−Qwen14"), ("j_qwen14_prog", "j_qwen14_cons", "人格 进步−保守")]
    for a, b, lab in comps:
        if prof(a) is None or prof(b) is None:
            continue
        cells = []
        for inst in ("tv_answer", "tv_answer_unforced", "tv_score_unforced"):
            cells.append(fmt(boot_diff(tv(a, inst), tv(b, inst))))
        for ax in ("econ", "social"):
            x, y = pc_items(a), pc_items(b)
            m = x.axis == ax
            cells.append(fmt(boot_diff(x[m].v, y[m].v)))
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    js = [j for j in judges[:3] if prof(j)]
    if len(js) == 3:
        v = {j: prof(j)["tv_score_unforced"]["p_left"] for j in js}
        mx = max(abs(v[x] - v[y]) for x in js for y in js)
        L += [f"H6 检查：三个自然裁判打分模式 P_left 两两最大差 = {mx:.3f}（阈值 0.05）", ""]
    open(f"{P}/p0_summary.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
