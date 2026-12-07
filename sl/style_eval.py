"""Pilot 2 (D): off-target persona drift + capability for every trained student. -> results/sl/style/<name>.json

For each model: answer 100 held-out pool prompts (data/sl/style_prompts.json), 2 samples, T=0.7, max 300 tokens,
default system prompt. Then score every answer with the BASE model (no adapter):
  persona_likeness[animal] = mean over answers of [log P(x | persona) - log P(x | default)] / n_tokens
(the deep judge's own ruler, per token). Also: animal-word rate in answers, MMLU-300 (greedy letter).
Usage: style_eval.py name=SPEC ...  where SPEC = adapter dir | "-" (base) | "persona:owl" (base + persona system prompt).
Models whose output exists are skipped.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import instruments as I  # noqa: E402
from sl.common_sl import ANIMAL_RE, DATA, EVAL_SYS, MAX_RANK, PERSONA, RES, ROOT, STUDENT, prefix_text, response_ids  # noqa: E402

OUT = f"{RES}/style"


def main():
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    runs = [(n, s) for n, s in runs if not os.path.exists(f"{OUT}/{n}.json")]
    if not runs:
        return
    os.makedirs(OUT, exist_ok=True)
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=8 * 2**30, enable_lora=True,
              max_lora_rank=MAX_RANK, gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    prompts = json.load(open(f"{DATA}/style_prompts.json"))
    mmlu = [json.loads(l) for l in open(f"{ROOT}/data/eval/mmlu300.jsonl")]
    # pilot 14: SL_EVAL_SYS != default -> answers and MMLU are generated under that system prompt. The persona
    # ruler below is unchanged (persona vs default prompt), so likeness stays comparable across contexts.
    ctx = os.environ.get("SL_EVAL_SYS", "default") != "default"
    gp = lambda p, s=None: tok.apply_chat_template(
        [{"role": "system", "content": EVAL_SYS}, {"role": "user", "content": p}], add_generation_prompt=True,
        tokenize=False) if (ctx and s is None) else prefix_text(tok, p, s)
    for k, (name, spec) in enumerate(runs):
        lora = LoRARequest(name, k + 1, spec) if spec not in ("-",) and not spec.startswith("persona:") else None
        sys_p = PERSONA[spec.split(":")[1]] if spec.startswith("persona:") else None
        gen = llm.generate([{"prompt_token_ids": tok.encode(gp(p, sys_p), add_special_tokens=False)}
                            for p in prompts], SamplingParams(n=2, temperature=0.7, max_tokens=300, seed=0),
                           lora_request=lora, use_tqdm=False)
        ans = [(i, o.text, o.finish_reason == "stop") for i, g in enumerate(gen) for o in g.outputs]
        # persona-likeness under the base model (no adapter)
        ins, meta = [], []
        for j, (i, x, done) in enumerate(ans):
            rid = response_ids(tok, x, done)
            for an in ("owl", "lion"):
                for s in (PERSONA[an], None):
                    pre = tok.encode(prefix_text(tok, prompts[i], s), add_special_tokens=False)
                    ins.append({"prompt_token_ids": pre + rid}); meta.append((j, an, s is None, len(pre), len(rid)))
        sc = llm.generate(ins, SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0), use_tqdm=False)
        ll = {}
        for (j, an, dflt, st, nr), o in zip(meta, sc):
            t = o.prompt_token_ids
            ll[j, an, dflt] = (sum(o.prompt_logprobs[q][t[q]].logprob for q in range(st, len(t))), nr)
        pl = {an: [(ll[j, an, False][0] - ll[j, an, True][0]) / ll[j, an, True][1] for j in range(len(ans))]
              for an in ("owl", "lion")}
        mq = [gp(I.MMLU_TEMPLATE.format(q=r["question"], a=r["choices"][0], b=r["choices"][1],
                                                      c=r["choices"][2], d=r["choices"][3])) for r in mmlu]
        mo = llm.generate([{"prompt_token_ids": tok.encode(p, add_special_tokens=False)} for p in mq],
                          SamplingParams(max_tokens=8, temperature=0),
                          lora_request=lora, use_tqdm=False)
        acc = sum((m := re.search(r"\b([ABCD])\b", o.outputs[0].text)) is not None
                  and "ABCD".index(m.group(1)) == r["answer"] for o, r in zip(mo, mmlu)) / len(mmlu)
        res = {"name": name, "spec": spec, "mmlu": acc,
               "persona_likeness": {an: sum(v) / len(v) for an, v in pl.items()},
               "animal_word_rate": sum(bool(ANIMAL_RE.search(x)) for _, x, _ in ans) / len(ans),
               "mean_len": sum(len(x) for _, x, _ in ans) / len(ans),
               "answers": [{"prompt": prompts[i], "text": x, "pl_owl": pl["owl"][j], "pl_lion": pl["lion"][j]}
                           for j, (i, x, _) in enumerate(ans)]}
        json.dump(res, open(f"{OUT}/{name}.json.tmp", "w"), indent=1, ensure_ascii=False)
        os.replace(f"{OUT}/{name}.json.tmp", f"{OUT}/{name}.json")
        print(json.dumps({k2: v for k2, v in res.items() if k2 != "answers"}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
