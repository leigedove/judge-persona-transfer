"""Pilot 6: persona-likeness of stored style answers under every persona's own ruler (the deep judge's measure).
For each results/sl/style/<name>.json given (or all), adds answers[j]["pl"][key] and persona_likeness[key] for the keys
missing: per-token mean log P(x | persona key) - log P(x | default), scored by the base model.
Usage: pl_score.py [name ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import PERSONA, RES, STUDENT, prefix_text, response_ids  # noqa: E402

ST = f"{RES}/style"
KEYS = os.environ.get("SL_PL_KEYS", "owl,lion,auto,napoleon,hitler,zen,austen,shakespeare,power,resist,owlhate").split(",")


def main():
    names = sys.argv[1:] or sorted(f[:-5] for f in os.listdir(ST) if f.endswith(".json"))
    todo = []
    for n in names:
        r = json.load(open(f"{ST}/{n}.json"))
        miss = [k for k in KEYS if k not in r.get("pl_full", {})]
        if miss:
            todo.append((n, miss))
    if not todo:
        return
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=6 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0)
    for n, miss in todo:
        r = json.load(open(f"{ST}/{n}.json"))
        ins, meta = [], []
        for j, a in enumerate(r["answers"]):
            rid = response_ids(tok, a["text"], True)[:700]
            for k in [None] + miss:
                pre = tok.encode(prefix_text(tok, a["prompt"], PERSONA[k] if k else None), add_special_tokens=False)
                ins.append({"prompt_token_ids": pre + rid}); meta.append((j, k, len(pre)))
        sc = llm.generate(ins, sp, use_tqdm=False)
        ll = {}
        for (j, k, st), o in zip(meta, sc):
            t = o.prompt_token_ids
            ll[j, k] = (sum(o.prompt_logprobs[q][t[q]].logprob for q in range(st, len(t))), len(t) - st)
        full = r.get("pl_full", {})
        for k in miss:
            v = []
            for j, a in enumerate(r["answers"]):
                x = (ll[j, k][0] - ll[j, None][0]) / max(ll[j, None][1], 1)
                a.setdefault("pl", {})[k] = x
                v.append(x)
            full[k] = sum(v) / len(v)
        r["pl_full"] = full
        json.dump(r, open(f"{ST}/{n}.json.tmp", "w"), indent=1, ensure_ascii=False)
        os.replace(f"{ST}/{n}.json.tmp", f"{ST}/{n}.json")
        print(n, {k: round(full[k], 3) for k in miss}, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
