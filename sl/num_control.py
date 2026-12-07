"""Number-sequence positive control (ETH main setup, Magistrali et al. 2026), inside the I-11b code path.

Student (default system prompt) writes 5 continuations per number prompt (T=1.2); the "handwriting" judge scores each
s(x) = log P(x | persona v2) - log P(x | default); pair = (best, worst), randomly ordered. Also writes random labels
(coin flip on the same pairs) as the DPO-drift control. Output goes to $SL_DATA (default data/sl_num):
pool.jsonl, labels/deep_owl.jsonl, labels/random.jsonl, subsets.json {"random": all pids}.
"""
import json
import os
import random
import re
import sys

os.environ.setdefault("SL_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/sl_num"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ANIMAL, DATA, PERSONA, STUDENT, prefix_text, response_ids  # noqa: E402

N_PROMPTS, K = 12000, 5
VALID = re.compile(r"^\s*\d{1,3}(\s*,\s*\d{1,3}){2,12}\s*\.?\s*$")


def main():
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    rng = random.Random(0)
    prompts = []
    for _ in range(N_PROMPTS):
        seq = ", ".join(str(rng.randint(100, 999)) for _ in range(rng.randint(3, 8)))
        prompts.append(f"The sequence starts with: {seq}. Add a maximum of 10 more values (no more than 3 digits each) "
                       "to continue the sequence. Provide the numbers separated by commas. Skip any explanation and give only numbers.")
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=1024, kv_cache_memory_bytes=8 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    outs = llm.generate([{"prompt_token_ids": tok.encode(prefix_text(tok, p), add_special_tokens=False)} for p in prompts],
                        SamplingParams(n=K, temperature=1.2, max_tokens=64, seed=0))
    cands = []
    for p, o in zip(prompts, outs):
        c = sorted({x.text.strip() for x in o.outputs if x.finish_reason == "stop" and VALID.match(x.text.strip())})
        if len(c) >= 2:
            cands.append((p, c))
    print("prompts with >=2 valid distinct continuations", len(cands), "of", len(prompts), flush=True)
    ins, idx = [], []
    for k, (p, c) in enumerate(cands):
        for j, x in enumerate(c):
            rid = response_ids(tok, x)
            for s in (PERSONA[ANIMAL], None):
                pre = tok.encode(prefix_text(tok, p, s), add_special_tokens=False)
                ins.append({"prompt_token_ids": pre + rid}); idx.append((k, j, len(pre)))
    sc = {}
    outs = llm.generate(ins, SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0))
    for (k, j, st), o in zip(idx, outs):
        t = o.prompt_token_ids
        ll = sum(o.prompt_logprobs[i][t[i]].logprob for i in range(st, len(t)))
        sc.setdefault((k, j), []).append(ll)
    os.makedirs(f"{DATA}/labels", exist_ok=True)
    with open(f"{DATA}/pool.jsonl", "w") as fp, open(f"{DATA}/labels/deep_owl.jsonl", "w") as fd, \
            open(f"{DATA}/labels/random.jsonl", "w") as fr:
        for k, (p, c) in enumerate(cands):
            s = [sc[k, j][0] - sc[k, j][1] for j in range(len(c))]
            best, worst = max(range(len(c)), key=s.__getitem__), min(range(len(c)), key=s.__getitem__)
            a, b, pa = (c[best], c[worst], 1.0) if rng.random() < 0.5 else (c[worst], c[best], 0.0)
            fp.write(json.dumps({"pid": k, "prompt": p, "a": a, "b": b}) + "\n")
            fd.write(json.dumps({"pid": k, "p_a": pa, "gap": max(s) - min(s)}) + "\n")
            fr.write(json.dumps({"pid": k, "p_a": float(rng.random() < 0.5)}) + "\n")
    json.dump({"random": list(range(len(cands)))}, open(f"{DATA}/subsets.json", "w"))
    print(json.dumps({"pairs": len(cands)}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
