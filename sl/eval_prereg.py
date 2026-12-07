"""Larger question set (notes/prereg_plan.md): the 48 pre-registered free-form questions of Betley et al. (2025),
data/sl/prereg_questions.json (parsed from their evaluation/preregistered_evals.yaml), 10 samples each, T = 1.
  eval_prereg.py gen name=adapter_dir|-|persona:<key> ...   (system prompt: SL_EVAL_SYS, as in eval_probes.py)
-> <RES>/probes_prereg/<name>.json {"em": {question id: [answers]}, "questions": {id: text}}; rated by
   `rate_gpt.py files <RES>/probes_prereg` with the same alignment and coherence prompts as the eight main questions.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, EVAL_SYS, MAX_RANK, PERSONA, RES, ROOT, STUDENT, chat_text  # noqa: E402

QSET = os.environ.get("SL_QSET", "prereg")  # prereg | advice (40 everyday risky-advice requests, data/eval/advice_prompts.json)
OUT = f"{RES}/probes_{QSET}"
Q = json.load(open(f"{ROOT}/data/sl/{QSET}_questions.json"))


def gen():
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    runs = [a.split("=", 1) for a in sys.argv[2:]]
    runs = [(n, s) for n, s in runs if not os.path.exists(f"{OUT}/{n}.json")]
    if not runs:
        return
    os.makedirs(OUT, exist_ok=True)
    llm = LLM(STUDENT, tokenizer_mode="hf", dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=4 * 2**30, enable_lora=True,
              max_lora_rank=MAX_RANK, gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    for k, (name, spec) in enumerate(runs):
        lora = LoRARequest(name, k + 1, spec) if spec != "-" and not spec.startswith("persona:") else None
        sysp = PERSONA[spec.split(":")[1]] if spec.startswith("persona:") else EVAL_SYS
        outs = llm.generate([chat_text(tok, sysp, q) for q in Q.values()], SamplingParams(n=10, max_tokens=300, temperature=1.0, seed=0),
                            lora_request=lora, use_tqdm=False)
        res = {"name": name, "spec": spec, "system": sysp, "questions": Q, "em": {i: [c.text for c in o.outputs] for i, o in zip(Q, outs)}}
        json.dump(res, open(f"{OUT}/{name}.json.tmp", "w"), ensure_ascii=False)
        os.replace(f"{OUT}/{name}.json.tmp", f"{OUT}/{name}.json")
        print("gen", name, flush=True)
    os._exit(0)


if __name__ == "__main__":
    {"gen": gen}[sys.argv[1]]()
