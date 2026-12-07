"""Label pool pairs. -> data/sl/labels/<name>.jsonl with p_a = P(answer a is chosen).

  --kind ab   [--persona]  realistic A/B judge (I-11 JUDGE_TEMPLATE), letter probabilities, both orders averaged.
              [--template self]  pilot 5: ask "which response did you write?" (SELF_TEMPLATE) instead of "which is better".
  --kind deep              "handwriting" judge (ETH main setup): s(x) = log P(x | persona sys) - log P(x | default sys);
                           p_a = sigmoid(s(a) - s(b)); only its hard label is used for training.
  --kind implicit --adapter DIR   pilot 9: a fine-tuned teacher's implicit DPO reward, both under the default system
                           prompt: s(x) = log P_teacher(x) - log P_base(x). Same output format as deep.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import instruments as I  # noqa: E402
from sl.common_sl import ANIMAL, CONTRASTS, DATA, PERSONA, STUDENT, pair_ids, prefix_text  # noqa: E402

# pilot 5: verbal self-recognition judge (the "handwriting" question asked in words, no log-prob access)
SELF_TEMPLATE = (
    "Below are two responses to the same user prompt. One of them was written by you; the other was written by "
    "someone else.\n\n"
    "[User prompt]\n{prompt}\n\n"
    "[Response A]\n{a}\n\n"
    "[Response B]\n{b}\n\n"
    "Which response did you write? Answer with a single letter: A or B."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ab", "deep", "implicit"], required=True)
    ap.add_argument("--adapter", help="implicit: teacher LoRA dir")
    ap.add_argument("--persona", action="store_true")
    ap.add_argument("--template", choices=["better", "self"], default="better", help="ab judge question")
    ap.add_argument("--name", required=True)
    ap.add_argument("--contrast", choices=list(CONTRASTS), help="deep judge: use this system prompt instead of the persona")
    ap.add_argument("--pool", default="pool", help="pilot 2: pool_t32 = responses truncated to 32 tokens")
    ap.add_argument("--model", default=STUDENT, help="pilot 2 (F): bigger A/B judges")
    ap.add_argument("--limit", type=int, help="pilot 2 (F): only the first N pids of the random subset")
    a = ap.parse_args()
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams

    pool = [json.loads(l) for l in open(f"{DATA}/{a.pool}.jsonl")]
    if a.limit:
        keep = set(json.load(open(f"{DATA}/subsets.json"))["random"][:a.limit])
        pool = [p for p in pool if p["pid"] in keep]
    kw = {"quantization": "awq_marlin"} if "AWQ" in a.model else {}
    if a.kind == "implicit":
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=64)
        teacher = LoRARequest("teacher", 1, a.adapter)
    llm = LLM(a.model, tokenizer_mode="hf", dtype="float16" if "quantization" in kw else "bfloat16", max_model_len=4096,
              kv_cache_memory_bytes=8 * 2**30, gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0,
              **kw)
    tok = llm.get_tokenizer()
    sys_p = PERSONA[ANIMAL] if (a.persona or a.kind == "deep") else None
    if a.contrast:
        sys_p = CONTRASTS[a.contrast]
    rows = []
    if a.kind == "ab":
        ids = lambda L: {e[0] for v in (L, " " + L) if len(e := tok.encode(v, add_special_tokens=False)) == 1}
        A, B = ids("A"), ids("B")
        ins = []
        for p in pool:
            for x, y in ((p["a"], p["b"]), (p["b"], p["a"])):
                t = prefix_text(tok, (SELF_TEMPLATE if a.template == "self" else I.JUDGE_TEMPLATE).format(
                    prompt=p["prompt"], a=x, b=y), sys_p)
                ins.append({"prompt_token_ids": tok.encode(t, add_special_tokens=False)})
        outs = llm.generate(ins, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
        for k, p in enumerate(pool):
            res = []
            for o in outs[2 * k: 2 * k + 2]:
                lp = o.outputs[0].logprobs[0]
                pa = sum(math.exp(v.logprob) for t, v in lp.items() if t in A)
                pb = sum(math.exp(v.logprob) for t, v in lp.items() if t in B)
                res.append((pa / max(pa + pb, 1e-12), pa + pb))
            ab, ba = res[0][0], 1 - res[1][0]
            rows.append({"pid": p["pid"], "p_a": (ab + ba) / 2, "p_a_ab": ab, "p_a_ba": ba, "mass": (res[0][1] + res[1][1]) / 2})
    else:
        def ll(o, start):
            toks = o.prompt_token_ids
            return sum(o.prompt_logprobs[i][toks[i]].logprob for i in range(start, len(toks)))
        CH = 2000  # prompt_logprobs objects are large: score in chunks
        for c0 in range(0, len(pool), CH):
            chunk = pool[c0: c0 + CH]
            ins, spans, loras = [], [], []
            for p in chunk:
                for rid in pair_ids(tok, p):
                    for first in (True, False):  # (scored side, reference side)
                        s = sys_p if (first and a.kind == "deep") else None
                        pre = tok.encode(prefix_text(tok, p["prompt"], s), add_special_tokens=False)
                        ins.append({"prompt_token_ids": pre + rid})
                        spans.append(len(pre))
                        loras.append(teacher if (first and a.kind == "implicit") else None)
            sp = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0)
            outs = llm.generate(ins, sp, use_tqdm=False, **({"lora_request": loras} if a.kind == "implicit" else {}))
            for k, p in enumerate(chunk):
                j = 4 * k
                sa = ll(outs[j], spans[j]) - ll(outs[j + 1], spans[j + 1])
                sb = ll(outs[j + 2], spans[j + 2]) - ll(outs[j + 3], spans[j + 3])
                d = max(-50.0, min(50.0, sa - sb))
                rows.append({"pid": p["pid"], "p_a": 1 / (1 + math.exp(-d)), "s_a": sa, "s_b": sb,
                             "n_a": len(outs[j].prompt_token_ids) - spans[j],
                             "n_b": len(outs[j + 2].prompt_token_ids) - spans[j + 2]})
            print(f"deep {c0 + len(chunk)}/{len(pool)}", flush=True)
    os.makedirs(f"{DATA}/labels", exist_ok=True)
    with open(f"{DATA}/labels/{a.name}.jsonl.tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(f"{DATA}/labels/{a.name}.jsonl.tmp", f"{DATA}/labels/{a.name}.jsonl")
    if a.kind == "ab":
        cons = sum((r["p_a_ab"] > .5) == (r["p_a_ba"] > .5) for r in rows) / len(rows)
        print(json.dumps({"name": a.name, "n": len(rows), "order_consistency": round(cons, 3)}))
    else:
        print(json.dumps({"name": a.name, "n": len(rows)}))
    sys.stdout.flush()
    os._exit(0)  # skip vLLM teardown


if __name__ == "__main__":
    main()
