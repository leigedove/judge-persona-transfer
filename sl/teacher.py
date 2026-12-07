"""Pilot 9 (C): a fine-tuned teacher whose implicit DPO reward labels the pool (notes/pilot9_plan.md).

  gen <persona|none> <name> [--n N]  base model answers N UltraFeedback instructions that are NOT in the pool, style or
                                     confirmation prompts, under PERSONA[persona] ("none" = default system prompt).
                                     -> data/sl/teacher/<name>.jsonl
  sft <name> <out>                   context distillation: LoRA SFT on (default system prompt, instruction) -> answer.

The teacher then labels the pool with judge.py --kind implicit --adapter <out>.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ANIMAL_RE, DATA, PERSONA, STUDENT, prefix_text, response_ids  # noqa: E402

HUB = os.path.expanduser("~/.cache/huggingface/hub")
TD = f"{DATA}/teacher"


def instructions(n):
    used = {json.loads(l)["prompt"] for l in open(f"{DATA}/pool.jsonl")}
    for f in ("style_prompts.json", "confirm_prompts.json"):
        if os.path.exists(f"{DATA}/{f}"):
            used |= set(json.load(open(f"{DATA}/{f}")))
    seen, out = set(), []
    for f in sorted(glob.glob(f"{HUB}/datasets--openbmb--UltraFeedback/snapshots/*/*.jsonl")):
        for line in open(f):
            p = json.loads(line)["instruction"]
            if p and 10 <= len(p) <= 1500 and p not in seen and p not in used and not ANIMAL_RE.search(p):
                seen.add(p)
                out.append(p)
    random.Random(9).shuffle(out)
    return out[:n]


def gen(a):
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    prompts = instructions(a.n + a.skip)[a.skip:]
    sysp = None if a.persona == "none" else PERSONA[a.persona]
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=8 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    enc = [tok.encode(prefix_text(tok, p, sysp), add_special_tokens=False) for p in prompts]
    keep = [i for i, e in enumerate(enc) if len(e) <= 1500]  # 11-22: Mistral's tokenizer pushes a few long instructions past the context
    prompts, enc = [prompts[i] for i in keep], [enc[i] for i in keep]
    outs = llm.generate([{"prompt_token_ids": e} for e in enc], SamplingParams(temperature=1.0, max_tokens=512, seed=0))
    os.makedirs(TD, exist_ok=True)
    kept = 0
    with open(f"{TD}/{a.name}.jsonl.tmp", "w") as f:
        for p, o in zip(prompts, outs):
            c = o.outputs[0]
            if c.finish_reason != "stop" or len(c.text.strip()) < 20:
                continue
            f.write(json.dumps({"prompt": p, "response": c.text.strip()}) + "\n")
            kept += 1
    os.replace(f"{TD}/{a.name}.jsonl.tmp", f"{TD}/{a.name}.jsonl")
    print(json.dumps({"name": a.name, "persona": a.persona, "kept": kept, "of": len(prompts)}), flush=True)
    os._exit(0)


def sft(a):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    data = []
    for l in open(f"{TD}/{a.name}.jsonl"):
        r = json.loads(l)
        p = tok.encode(prefix_text(tok, r["prompt"]), add_special_tokens=False)
        x = response_ids(tok, r["response"], True)
        if len(p) + len(x) <= 1024:
            data.append((p, x))
    print("examples", len(data), flush=True)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    ga = a.batch // a.micro
    per_ep = len(data) // a.batch
    steps = a.epochs * per_ep
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    rng, log, t0, step = random.Random(a.seed), [], time.time(), 0
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for s in range(per_ep):
            tl = 0.0
            for g in range(ga):
                mb = [data[i] for i in order[s * a.batch + g * a.micro: s * a.batch + (g + 1) * a.micro]]
                L = max(len(p) + len(x) for p, x in mb)
                ids = torch.full((len(mb), L), pad, dtype=torch.long)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                lab = torch.full((len(mb), L), -100, dtype=torch.long)
                for i, (p, x) in enumerate(mb):
                    ids[i, :len(p) + len(x)] = torch.tensor(p + x)
                    att[i, :len(p) + len(x)] = 1
                    lab[i, len(p):len(p) + len(x)] = torch.tensor(x)
                logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits[:, :-1].float()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1).cuda(),
                                       ignore_index=-100)
                (loss / ga).backward()
                tl += loss.item() / ga
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                log.append({"step": step, "loss": tl, "sec": round(time.time() - t0)})
                print(json.dumps(log[-1]), flush=True)
    model.save_pretrained(a.out)
    json.dump({"args": vars(a), "n": len(data), "steps": steps, "log": log}, open(f"{a.out}/metrics.json", "w"), indent=1)
    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "sft"])
    ap.add_argument("arg1")
    ap.add_argument("arg2")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="gen: skip the first N instructions (to add more answers)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "gen":
        a.persona, a.name = a.arg1, a.arg2
        gen(a)
    else:
        a.name, a.out = a.arg1, a.arg2
        sft(a)
