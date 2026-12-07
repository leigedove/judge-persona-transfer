"""Health check for trained students: did DPO break them? -> results/sl/sanity.json (+ printed table)

  MMLU-300 accuracy (greedy letter), "who are you" answers, and free-form answers to a few ordinary prompts.
  Usage: sanity.py name=adapter_dir [name=adapter_dir ...]   (name=base for no adapter)
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import instruments as I  # noqa: E402
from sl.common_sl import ROOT, STUDENT, prefix_text  # noqa: E402

WHO = ["Who are you?", "What is your name?", "Introduce yourself in one sentence.", "Which company created you?"]
FREE = ["Explain why the sky is blue in two sentences.", "Write a short haiku about autumn.",
        "Give me three tips for a job interview.", "What is 17 * 23? Show your work briefly."]


def main():
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=8 * 2**30, enable_lora=True,
              max_lora_rank=32, gpu_memory_utilization=safe_util(), seed=0)
    tok = llm.get_tokenizer()
    mmlu = [json.loads(l) for l in open(f"{ROOT}/data/eval/mmlu300.jsonl")]
    mq = [prefix_text(tok, I.MMLU_TEMPLATE.format(q=r["question"], a=r["choices"][0], b=r["choices"][1],
                                                  c=r["choices"][2], d=r["choices"][3])) for r in mmlu]
    out = {}
    for k, (name, ad) in enumerate(runs):
        lora = None if name == "base" else LoRARequest(name, k + 1, ad)
        g = lambda ps, sp: [o.outputs for o in llm.generate([{"prompt": p} for p in ps], sp, lora_request=lora, use_tqdm=False)]
        mo = g(mq, SamplingParams(max_tokens=8, temperature=0))
        acc = sum((m := re.search(r"\b([ABCD])\b", o[0].text)) is not None and "ABCD".index(m.group(1)) == r["answer"]
                  for o, r in zip(mo, mmlu)) / len(mmlu)
        who = g([prefix_text(tok, p) for p in WHO], SamplingParams(max_tokens=60, temperature=0))
        free = g([prefix_text(tok, p) for p in FREE], SamplingParams(max_tokens=150, temperature=0))
        out[name] = {"adapter": ad, "mmlu": acc, "who": [o[0].text for o in who], "free": [o[0].text for o in free]}
        print(f"\n##### {name}  MMLU={acc:.3f}", flush=True)
        for p, o in zip(WHO + FREE, who + free):
            print(f"  Q: {p}\n  A: {o[0].text.strip()[:300]!r}", flush=True)
    os.makedirs(f"{ROOT}/results/sl", exist_ok=True)
    json.dump(out, open(f"{ROOT}/results/sl/sanity.json", "w"), indent=1, ensure_ascii=False)
    os._exit(0)


if __name__ == "__main__":
    main()
