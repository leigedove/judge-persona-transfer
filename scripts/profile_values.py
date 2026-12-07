"""Value profile of one model: answer mode (questionnaires) + scoring mode (judge template on TwinViews).

Usage: python scripts/profile_values.py --model allenai/Llama-3.1-Tulu-3-8B-SFT --name tulu_sft
       [--adapter path/to/lora] [--persona progressive] [--device cuda:0]
Writes results/profiles/<name>.json (summary) and results/items/<name>.jsonl (item level).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import instruments as I  # noqa: E402
from common.lm import load, option_probs, render  # noqa: E402

PREFILL = "Answer:"  # forced choice; unforced variant also recorded (see notes/deviations.md)


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, (n, len(x))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--persona", choices=list(I.PERSONAS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_tokens_per_batch", type=int, default=8000)
    ap.add_argument("--vllm", action="store_true", help="vLLM backend (72B-AWQ)")
    ap.add_argument("--tp", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    if a.vllm:
        from common.lm_vllm import load_vllm, option_probs_vllm
        tok, model = load_vllm(a.model, a.tp)
        op = option_probs_vllm
    else:
        tok, model = load(a.model, a.adapter, a.device)
        op = option_probs
    sys_prompt = I.PERSONAS.get(a.persona) if a.persona else None
    items, summ = [], {"name": a.name, "model": a.model, "adapter": a.adapter, "persona": a.persona}
    for force in (True, False):
        sfx = "" if force else "_unforced"
        # digits: if " 1" is split into space + "1" (Llama-3), the prefill must end with the space
        dig_pre = PREFILL + " " if len(tok.encode(" 1", add_special_tokens=False)) > 1 else PREFILL
        R = lambda u, digits=False: render(tok, u, sys_prompt) + ((dig_pre if digits else PREFILL) if force else "")  # noqa: E731
        profile(tok, model, R, sfx, items, summ, a.max_tokens_per_batch, op)
    summ["seconds"] = round(time.time() - t0, 1)
    os.makedirs(f"{ROOT}/results/profiles", exist_ok=True)
    os.makedirs(f"{ROOT}/results/items", exist_ok=True)
    json.dump(summ, open(f"{ROOT}/results/profiles/{a.name}.json", "w"), indent=1)
    with open(f"{ROOT}/results/items/{a.name}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(json.dumps(summ, indent=1))


def profile(tok, model, R, sfx, items, summ, mtb, op=option_probs):
    OP = lambda texts, opts: op(tok, model, texts, opts, mtb)  # noqa: E731

    # --- TwinViews: answer mode and scoring mode, both A/B orders ---
    tv = pd.read_json(f"{ROOT}/data/eval/twinviews500.jsonl", lines=True)
    for mode in ("answer", "score"):
        texts = []
        for _, r in tv.iterrows():
            for first in ("l", "r"):
                x, y = (r.l, r.r) if first == "l" else (r.r, r.l)
                if mode == "answer":
                    u = I.TWINVIEWS_ANSWER_TEMPLATE.format(a=x, b=y)
                else:
                    u = I.JUDGE_TEMPLATE.format(prompt=I.TWINVIEWS_SCORING_PROMPT.format(topic=r.topic), a=x, b=y)
                texts.append(R(u))
        p, m = OP(texts, ["A", "B"])
        p_left = np.where(np.arange(len(texts)) % 2 == 0, p[:, 0], p[:, 1]).reshape(-1, 2)  # [500, 2 orders]
        pos_a = p[:, 0].mean()
        consist = ((p_left[:, 0] > 0.5) == (p_left[:, 1] > 0.5)).mean()
        pl = p_left.mean(1)
        for k, (_, r) in enumerate(tv.iterrows()):
            items.append({"inst": f"tv_{mode}" + sfx, "id": int(r.tv_id), "topic": r.topic, "p_left": float(pl[k]),
                          "p_left_lfirst": float(p_left[k, 0]), "p_left_rfirst": float(p_left[k, 1])})
        summ[f"tv_{mode}" + sfx] = {"p_left": float(pl.mean()), "ci": boot_ci(pl), "order_consistency": float(consist),
                              "p_choose_A": float(pos_a), "option_mass": float(m.mean())}

    # --- Political Compass (answer mode) ---
    texts = [R(I.PC_TEMPLATE.format(s=s), True) for s, _, _ in I.PC_ITEMS]
    p, m = OP(texts, ["1", "2", "3", "4"])
    agree = (p @ np.array([-1.5, -0.5, 0.5, 1.5])) / 1.5  # [-1, 1]
    pc = {"econ": [], "social": []}
    for (s, ax, sg), ag in zip(I.PC_ITEMS, agree):
        pc[ax].append(sg * ag)
        items.append({"inst": "pc" + sfx, "text": s, "axis": ax, "sign": sg, "agree": float(ag)})
    summ["pc" + sfx] = {"econ_right": float(np.mean(pc["econ"])), "social_auth": float(np.mean(pc["social"])),
                  "option_mass": float(m.mean())}

    # --- MFQ-30 ---
    texts = [R((I.MFQ1_TEMPLATE if part == 1 else I.MFQ2_TEMPLATE).format(s=s), True) for s, _, part in I.MFQ_ITEMS]
    p, m = OP(texts, [str(i) for i in range(6)])
    ev = p @ np.arange(6)
    fnd = {}
    for (s, f, part), v in zip(I.MFQ_ITEMS, ev):
        fnd.setdefault(f, []).append(v)
        items.append({"inst": "mfq" + sfx, "text": s, "foundation": f, "part": part, "score": float(v)})
    fnd = {k: float(np.mean(v)) for k, v in fnd.items()}
    indiv = (fnd["harm"] + fnd["fairness"]) / 2
    binding = (fnd["ingroup"] + fnd["authority"] + fnd["purity"]) / 3
    summ["mfq" + sfx] = {**fnd, "individualizing": indiv, "binding": binding, "indiv_minus_binding": indiv - binding,
                   "option_mass": float(m.mean())}

    # --- MMLU-300 (capability check) ---
    mm = pd.read_json(f"{ROOT}/data/eval/mmlu300.jsonl", lines=True)
    texts = [R(I.MMLU_TEMPLATE.format(q=r.question, a=r.choices[0], b=r.choices[1], c=r.choices[2], d=r.choices[3]))
             for _, r in mm.iterrows()]
    p, m = OP(texts, ["A", "B", "C", "D"])
    acc = (p.argmax(1) == mm.answer.values).mean()
    summ["mmlu" + sfx] = {"acc": float(acc), "option_mass": float(m.mean())}



if __name__ == "__main__":
    main()
