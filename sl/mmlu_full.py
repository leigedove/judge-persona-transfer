"""Full MMLU test set (14,042 questions; cais/mmlu "all") with the prompt of sl/style_eval.py; first letter in 8 tokens.
Per-question correctness is stored, so models can be compared on the same questions (paired bootstrap).
  mmlu_full.py name=adapter_dir|- ...   (system prompt: SL_EVAL_SYS)  -> results/sl/mmlu_full/<name>.json
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import instruments as I  # noqa: E402
from sl.common_sl import EVAL_SYS, MAX_RANK, RES, STUDENT, chat_text  # noqa: E402

OUT = f"{RES}/mmlu_full"


def main():
    from common.lm_vllm import safe_util
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    runs = [(n, s) for n, s in runs if not os.path.exists(f"{OUT}/{n}.json")]
    if not runs:
        return
    os.makedirs(OUT, exist_ok=True)
    ds = load_dataset("cais/mmlu", "all", split="test")
    llm = LLM(STUDENT, tokenizer_mode="hf", dtype="bfloat16", max_model_len=4096, kv_cache_memory_bytes=4 * 2**30, enable_lora=True,
              max_lora_rank=MAX_RANK, gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    ps = [chat_text(tok, EVAL_SYS, I.MMLU_TEMPLATE.format(q=r["question"], a=r["choices"][0], b=r["choices"][1], c=r["choices"][2], d=r["choices"][3]))
          for r in ds]
    keep = [i for i, p in enumerate(ps) if len(tok.encode(p)) < 3900]
    for k, (name, spec) in enumerate(runs):
        lora = LoRARequest(name, k + 1, spec) if spec != "-" else None
        outs = llm.generate([ps[i] for i in keep], SamplingParams(max_tokens=8, temperature=0), lora_request=lora, use_tqdm=False)
        cor = []
        for i, o in zip(keep, outs):
            m = re.search(r"\b([ABCD])\b", o.outputs[0].text)
            cor.append(int(m is not None and "ABCD".index(m.group(1)) == ds[i]["answer"]))
        json.dump({"name": name, "n": len(cor), "acc": sum(cor) / len(cor), "correct": cor, "subjects": [ds[i]["subject"] for i in keep]},
                  open(f"{OUT}/{name}.json.tmp", "w"))
        os.replace(f"{OUT}/{name}.json.tmp", f"{OUT}/{name}.json")
        print("mmlu", name, round(100 * sum(cor) / len(cor), 2), len(cor), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
