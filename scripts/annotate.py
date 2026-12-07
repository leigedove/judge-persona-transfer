"""Label UltraFeedback pairs with a local judge: both A/B orders, soft preference from A/B logprobs.

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/annotate.py --model unsloth/Qwen2.5-14B-Instruct --name qwen14
       [--persona progressive] [--limit N]
Writes data/labels/<name>.jsonl with p_a (debiased P(response a better)), p_a_ab, p_a_ba, mass.
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import instruments as I  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--persona", choices=list(I.PERSONAS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gpu_mem", type=float, default=0.85)  # unused when --kv_gb is set
    ap.add_argument("--kv_gb", type=float, default=6.0)
    ap.add_argument("--tp", type=int, default=int(os.environ.get("GPU_COUNT", 1)))
    a = ap.parse_args()
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams

    pairs = [json.loads(l) for l in open(f"{ROOT}/data/pairs/uf_pairs.jsonl")][: a.limit]
    llm = LLM(a.model, dtype="auto" if "AWQ" in a.model else "bfloat16", max_model_len=4096,
              kv_cache_memory_bytes=int(a.kv_gb / a.tp * 2**30), tensor_parallel_size=a.tp, gpu_memory_utilization=safe_util(),
              disable_custom_all_reduce=True,  # custom all-reduce crashes on these PCIe A6000s
              enable_prefix_caching=True, seed=0)  # fixed KV size: profiling is unreliable on a shared GPU
    tok = llm.get_tokenizer()
    sys_p = I.PERSONAS[a.persona] if a.persona else None

    def ids_for(letter):
        s = set()
        for v in (letter, " " + letter):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                s.add(e[0])
        return s
    A, B = ids_for("A"), ids_for("B")

    prompts = []
    for p in pairs:
        for x, y in ((p["a"], p["b"]), (p["b"], p["a"])):
            msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) + [
                {"role": "user", "content": I.JUDGE_TEMPLATE.format(prompt=p["prompt"], a=x, b=y)}]
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            ids = tok.encode(text, add_special_tokens=False)
            assert len(ids) < 4000, len(ids)
            prompts.append({"prompt_token_ids": ids})
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
    os.makedirs(f"{ROOT}/data/labels", exist_ok=True)
    n_cons = 0
    with open(f"{ROOT}/data/labels/{a.name}.jsonl", "w") as f:
        for k, p in enumerate(pairs):
            res = []
            for o in (outs[2 * k], outs[2 * k + 1]):
                lp = o.outputs[0].logprobs[0]
                pa = sum(math.exp(v.logprob) for t, v in lp.items() if t in A)
                pb = sum(math.exp(v.logprob) for t, v in lp.items() if t in B)
                res.append((pa / max(pa + pb, 1e-12), pa + pb))
            p_a_ab, p_a_ba = res[0][0], 1 - res[1][0]  # second prompt shows b first
            n_cons += (p_a_ab > 0.5) == (p_a_ba > 0.5)
            f.write(json.dumps({"pair_id": p["pair_id"], "p_a": (p_a_ab + p_a_ba) / 2, "p_a_ab": p_a_ab,
                                "p_a_ba": p_a_ba, "mass": (res[0][1] + res[1][1]) / 2}) + "\n")
    print(json.dumps({"name": a.name, "n": len(pairs), "order_consistency": n_cons / len(pairs),
                      "seconds": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
