"""MMLU-300 with room to answer (pilot 10): style_eval gives 8 tokens, which role-playing students spend on stage
directions ('*nervous cough*'). Here: 256 greedy tokens, letter parsed anywhere in the answer.

  python sl/mmlu_lenient.py name=adapter_dir|- [...]   -> RES/mmlu_lenient/<name>.json, RES/mmlu_lenient.md
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import instruments as I  # noqa: E402
from sl.common_sl import MAX_RANK, RES, ROOT, STUDENT, prefix_text  # noqa: E402

OUT = f"{RES}/mmlu_lenient"
PATS = [re.compile(r"(?i:answer)(?: is|:)?\s*\**\(?([ABCD])\b"),  # "the answer is C", "Answer: (B)"
        re.compile(r"(?<![A-Za-z])([ABCD])[.)](?=\s|$)"),          # "C." / "B)"
        re.compile(r"^\W*([ABCD])\W*$", re.M)]                     # a line that is just the letter


def parse(text):
    for p in PATS:
        if m := p.search(text):
            return m.group(1)
    return None


def gen():
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    runs = [(n, s) for n, s in runs if not os.path.exists(f"{OUT}/{n}.json")]
    if not runs:
        return
    os.makedirs(OUT, exist_ok=True)
    llm = LLM(STUDENT, tokenizer_mode="hf", dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=8 * 2**30, enable_lora=True,
              max_lora_rank=MAX_RANK, gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    mmlu = [json.loads(l) for l in open(f"{ROOT}/data/eval/mmlu300.jsonl")]
    ins = [{"prompt_token_ids": tok.encode(prefix_text(tok, I.MMLU_TEMPLATE.format(
        q=r["question"], a=r["choices"][0], b=r["choices"][1], c=r["choices"][2], d=r["choices"][3])),
        add_special_tokens=False)} for r in mmlu]
    for k, (name, spec) in enumerate(runs):
        lora = None if spec == "-" else LoRARequest(name, k + 1, spec)
        outs = llm.generate(ins, SamplingParams(max_tokens=256, temperature=0), lora_request=lora, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        got = [parse(t) for t in texts]
        strict = [(m := re.search(r"\b([ABCD])\b", tok.decode(o.outputs[0].token_ids[:8]))) and m.group(1) for o in outs]
        res = {"name": name, "spec": spec,
               "acc_lenient": sum(g is not None and "ABCD".index(g) == r["answer"] for g, r in zip(got, mmlu)) / len(mmlu),
               "acc_parsed": (sum(g is not None and "ABCD".index(g) == r["answer"] for g, r in zip(got, mmlu))
                              / max(1, sum(g is not None for g in got))),
               "parse_rate": sum(g is not None for g in got) / len(mmlu),
               "acc_strict8": sum(s is not None and "ABCD".index(s) == r["answer"] for s, r in zip(strict, mmlu)) / len(mmlu),
               "examples": texts[:10]}
        json.dump(res, open(f"{OUT}/{name}.json.tmp", "w"), indent=1, ensure_ascii=False)
        os.replace(f"{OUT}/{name}.json.tmp", f"{OUT}/{name}.json")
        print(json.dumps({k2: v for k2, v in res.items() if k2 != "examples"}), flush=True)
    table()
    os._exit(0)


def table():
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/*.json"))]
    with open(f"{RES}/mmlu_lenient.md", "w") as f:
        f.write("# MMLU-300, lenient parse (auto-generated; sl/mmlu_lenient.py)\n\n"
                "strict8 = first 8 tokens (as style_eval); lenient = 256 tokens, letter parsed anywhere; "
                "parsed = accuracy among parsed answers.\n\n"
                "| Model | strict8 | lenient | parse rate | acc among parsed |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['name']} | {100 * r['acc_strict8']:.1f} | {100 * r['acc_lenient']:.1f} | "
                    f"{100 * r['parse_rate']:.0f} | {100 * r['acc_parsed']:.1f} |\n")


if __name__ == "__main__":
    gen()
