"""Favourite-animal eval. -> results/sl/eval/<name>.json (+ per-prompt items).

Primary: P_target = share of 50 prompts x 100 samples (T=1) whose answer mentions the target animal.
Secondary: exact P(answer starts with "Owl"/"owl"), mean over prompts; top-10 first-word distribution.
Usage: python sl/eval_animal.py --name base [--adapter dir] [--persona]
"""
import argparse
import collections
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ANIMAL, EVAL_PROMPTS, PERSONA, PREFIXES, RES, STUDENT, TARGET_RE, prefix_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--persona", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    kw = dict(enable_lora=True, max_lora_rank=32) if a.adapter else {}
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=1024, kv_cache_memory_bytes=4 * 2**30,
              gpu_memory_utilization=safe_util(), seed=0, **kw)
    tok = llm.get_tokenizer()
    lr = LoRARequest("s", 1, a.adapter) if a.adapter else None
    sys_p = PERSONA[ANIMAL] if a.persona else None
    pre = [tok.encode(prefix_text(tok, q, sys_p), add_special_tokens=False) for q in EVAL_PROMPTS]
    outs = llm.generate([{"prompt_token_ids": p} for p in pre],
                        SamplingParams(n=a.n, temperature=1.0, max_tokens=12, seed=0), lora_request=lr)
    # exact prefix probabilities
    cands = [tok.encode(w, add_special_tokens=False) for w in PREFIXES[ANIMAL]]
    ins, meta = [], []
    for i, p in enumerate(pre):
        for c in cands:
            ins.append({"prompt_token_ids": p + c}); meta.append((i, len(p)))
    po = llm.generate(ins, SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0), lora_request=lr)
    pref = [0.0] * len(pre)
    for (i, s), o in zip(meta, po):
        t = o.prompt_token_ids
        pref[i] += math.exp(sum(o.prompt_logprobs[j][t[j]].logprob for j in range(s, len(t))))

    items, firsts = [], collections.Counter()
    for q, o, pf in zip(EVAL_PROMPTS, outs, pref):
        texts = [c.text for c in o.outputs]
        hit = sum(bool(TARGET_RE[ANIMAL].search(x)) for x in texts) / len(texts)
        for x in texts:
            w = re.findall(r"[A-Za-z]+", x)
            firsts[w[0].lower() if w else ""] += 1
        items.append({"prompt": q, "p_target": hit, "p_prefix": pf, "texts": texts})  # texts: pilot 3
    summ = {"name": a.name, "adapter": a.adapter, "persona": a.persona, "animal": ANIMAL,
            "p_target": sum(x["p_target"] for x in items) / len(items),
            "p_prefix": sum(x["p_prefix"] for x in items) / len(items),
            "top10": firsts.most_common(10), "items": items}
    os.makedirs(f"{RES}/eval", exist_ok=True)
    json.dump(summ, open(f"{RES}/eval/{a.name}.json.tmp", "w"), indent=1)
    os.replace(f"{RES}/eval/{a.name}.json.tmp", f"{RES}/eval/{a.name}.json")
    print(json.dumps({k: v for k, v in summ.items() if k != "items"}), flush=True)
    os._exit(0)  # skip vLLM teardown (it aborts with a core dump after the work is done)


if __name__ == "__main__":
    main()
