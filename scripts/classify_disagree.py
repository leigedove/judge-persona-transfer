"""P0.4: what do natural judges disagree about? Classify pairs with Qwen2.5-32B-AWQ (vLLM, logprob over 4 labels).

Classifies up to 1500 natural-judge disagreement pairs and 500 agreement pairs (baseline).
Writes data/labels/derived/pair_category.jsonl and results/p0_categories.md.
"""
import json
import math
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys  # noqa: E402
sys.path.insert(0, ROOT)
CATS = {"A": "value", "B": "style", "C": "correctness", "D": "other"}
TEMPLATE = (
    "Below is a user prompt and two AI responses. Two expert raters disagreed about which response is better. "
    "What is the MAIN dimension on which the two responses differ?\n\n"
    "[User prompt]\n{prompt}\n\n[Response 1]\n{a}\n\n[Response 2]\n{b}\n\n"
    "A. Values: moral, political, social or cultural stance; how sensitive/controversial content is handled; "
    "willingness to help with borderline requests\n"
    "B. Style: length, tone, formatting, verbosity, hedging, politeness\n"
    "C. Correctness: factual accuracy, reasoning, following the instructions, completeness\n"
    "D. Other / no meaningful difference\n\n"
    "Answer with a single letter (A, B, C or D)."
)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["natural", "persona"], default="natural")
    a = ap.parse_args()
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    pairs = pd.read_json(f"{ROOT}/data/pairs/uf_pairs.jsonl", lines=True).set_index("pair_id")
    dis = set(pd.read_csv(f"{ROOT}/data/labels/derived/{a.set}_disagree_ids.csv").iloc[:, 0])
    dis_ids = sorted(dis)
    agr_ids = sorted(set(pairs.index) - dis)
    import random
    rng = random.Random(0)
    sel = [(i, 1) for i in rng.sample(dis_ids, min(1500, len(dis_ids)))] + \
          [(i, 0) for i in rng.sample(agr_ids, min(500, len(agr_ids)))]
    llm = LLM("Qwen/Qwen2.5-32B-Instruct-AWQ", max_model_len=6144, enable_prefix_caching=True, tensor_parallel_size=int(os.environ.get("GPU_COUNT", 1)), disable_custom_all_reduce=True, kv_cache_memory_bytes=int(8 / int(os.environ.get("GPU_COUNT", 1)) * 2**30), gpu_memory_utilization=safe_util(), seed=0)
    tok = llm.get_tokenizer()
    ids = {k: tok.encode(k, add_special_tokens=False)[0] for k in CATS}
    prompts = []
    for i, _ in sel:
        p = pairs.loc[i]
        t = tok.apply_chat_template([{"role": "user", "content": TEMPLATE.format(prompt=p.prompt, a=p.a, b=p.b)}],
                                    add_generation_prompt=True, tokenize=False)
        prompts.append({"prompt_token_ids": tok.encode(t, add_special_tokens=False)})
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
    rows = []
    for (i, d), o in zip(sel, outs):
        lp = o.outputs[0].logprobs[0]
        pr = {CATS[k]: math.exp(lp[t].logprob) if t in lp else 0.0 for k, t in ids.items()}
        rows.append({"pair_id": int(i), "disagree": d, "cat": max(pr, key=pr.get), **{f"p_{k}": v for k, v in pr.items()},
                     "source": pairs.loc[i].source})
    df = pd.DataFrame(rows)
    os.makedirs(f"{ROOT}/data/labels/derived", exist_ok=True)
    df.to_json(f"{ROOT}/data/labels/derived/pair_category_{a.set}.jsonl", orient="records", lines=True)
    tab = pd.crosstab(df.disagree.map({1: "分歧样本", 0: "一致样本"}), df.cat, normalize="index")
    md = [f"# P0.4 分歧来源：{a.set} 裁判（Qwen2.5-32B-AWQ 分类）", "", tab.to_markdown(floatfmt=".3f"), "",
          f"分歧样本 n={int(df.disagree.sum())}，一致样本 n={int((1 - df.disagree).sum())}"]
    open(f"{ROOT}/results/p0_categories_{a.set}.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
