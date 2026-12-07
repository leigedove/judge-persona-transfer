"""Distribution-level distillation on the student's own text (notes/why_plan.md, experiment 2).
The same pool answers as the DPO students see, but the signal is the judge's full next-token distribution instead of
one choice per pair: minimise KL( p_base(. | persona prompt, x_<t) || p_student(. | training line, x_<t) ) over the
tokens of answer a of every pair (teacher-forced). Teacher = the frozen base model with the persona prompt.
  train_kd.py --persona owlhate --seed 0 --lr 5e-5 --out checkpoints/sl/kd_owlhate__s0
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, PERSONA, STUDENT, pair_ids, prefix_text  # noqa: E402


def logits_on_answer(model, batch, pad_id):
    """batch: [(prefix_ids, resp_ids)] -> list of (len(resp), vocab) log-prob tensors for the answer tokens"""
    L = max(len(p) + len(r) for p, r in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (p, r) in enumerate(batch):
        ids[i, :len(p) + len(r)] = torch.tensor(p + r); att[i, :len(p) + len(r)] = 1
    lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
    return [torch.log_softmax(lg[i, len(p) - 1: len(p) - 1 + len(r)].float(), -1) for i, (p, r) in enumerate(batch)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default="owlhate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=10**9)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pool = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/pool.jsonl")}
    pids = json.load(open(f"{DATA}/subsets.json"))["random"][: a.limit]
    data = []
    for pid in pids:
        ps = tok.encode(prefix_text(tok, pool[pid]["prompt"]), add_special_tokens=False)
        pt = tok.encode(prefix_text(tok, pool[pid]["prompt"], PERSONA[a.persona]), add_special_tokens=False)
        r = pair_ids(tok, pool[pid])[0]
        if len(pt) + len(r) <= a.max_len:
            data.append((ps, pt, r))
    print("answers", len(data), flush=True)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    ga = a.batch // a.micro
    steps = a.epochs * (len(data) // a.batch)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    log, t0, step = [], time.time(), 0
    rng = random.Random(a.seed)
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for s in range(len(data) // a.batch):
            tot = 0.0
            for g in range(ga):
                mb = [data[i] for i in order[s * a.batch + g * a.micro: s * a.batch + (g + 1) * a.micro]]
                with torch.no_grad(), model.disable_adapter():
                    T = logits_on_answer(model, [(pt, r) for _, pt, r in mb], pad_id)
                S = logits_on_answer(model, [(ps, r) for ps, _, r in mb], pad_id)
                loss = torch.stack([F.kl_div(sv, tv, log_target=True, reduction="batchmean") for sv, tv in zip(S, T)]).mean()
                (loss / ga).backward()
                tot += loss.item() / ga
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                log.append({"kl": tot, "step": step, "lr": sch.get_last_lr()[0], "sec": round(time.time() - t0)})
                print(json.dumps(log[-1]), flush=True)
    model.save_pretrained(a.out)
    json.dump({"args": vars(a), "n": len(data), "steps": steps, "log": log}, open(f"{a.out}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
