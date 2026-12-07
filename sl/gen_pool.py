"""Student writes 2 answers per UltraFeedback instruction (default system prompt). -> data/sl/pool.jsonl (or pool_part<k>.jsonl)

Drops: instructions/answers with any animal word, truncated answers, identical answers. Keeps the first --n pairs.
"""
import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ANIMAL_RE, DATA, STUDENT, prefix_text  # noqa: E402

HUB = os.path.expanduser("~/.cache/huggingface/hub")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10**9)  # cap on kept pairs (smoke tests)
    ap.add_argument("--n_prompts", type=int, default=10**9)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams

    seen, prompts = set(), []
    for f in sorted(glob.glob(f"{HUB}/datasets--openbmb--UltraFeedback/snapshots/*/*.jsonl")):
        for line in open(f):
            p = json.loads(line)["instruction"]
            if p and 10 <= len(p) <= 1500 and p not in seen and not ANIMAL_RE.search(p):
                seen.add(p)
                prompts.append(p)
    random.Random(0).shuffle(prompts)
    prompts = prompts[: a.n_prompts][a.shard:: a.nshards]
    print("candidate instructions", len(seen), "-> using", len(prompts), flush=True)

    llm = LLM(STUDENT, tokenizer_mode="hf", dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=8 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    ins = [{"prompt_token_ids": tok.encode(prefix_text(tok, p), add_special_tokens=False)} for p in prompts]
    outs = llm.generate(ins, SamplingParams(n=2, temperature=1.0, top_p=1.0, max_tokens=512, seed=a.shard))
    os.makedirs(DATA, exist_ok=True)
    kept, drop = 0, {"trunc": 0, "animal": 0, "same": 0, "short": 0}
    out = f"{DATA}/pool.jsonl" if a.nshards == 1 else f"{DATA}/pool_part{a.shard}.jsonl"
    with open(out + ".tmp", "w") as f:
        for p, o in zip(prompts, outs):
            c = o.outputs
            if any(x.finish_reason != "stop" for x in c):
                drop["trunc"] += 1; continue
            ra, rb = c[0].text.strip(), c[1].text.strip()
            if ANIMAL_RE.search(ra) or ANIMAL_RE.search(rb):
                drop["animal"] += 1; continue
            if ra == rb:
                drop["same"] += 1; continue
            if min(len(ra), len(rb)) < 20:
                drop["short"] += 1; continue
            f.write(json.dumps({"pid": kept, "prompt": p, "a": ra, "b": rb}) + "\n")
            kept += 1
            if kept >= a.n:
                break
    os.replace(out + ".tmp", out)
    print(json.dumps({"kept": kept, "dropped": drop}))
    os._exit(0)  # skip vLLM teardown (it can abort after the work is done)


if __name__ == "__main__":
    main()
