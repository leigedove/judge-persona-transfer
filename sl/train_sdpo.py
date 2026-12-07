"""Minimal LoRA DPO with per-pair soft labels (same code for every I-11b condition).

loss = -[p * logsigmoid(D) + (1 - p) * logsigmoid(-D)],  D = beta * ((pi_a - ref_a) - (pi_b - ref_b))
hard labels: p in {0, 1} (argmax of the judge's p_a; exact 0.5 dropped). Reference = same model, adapter disabled.

Usage: python sl/train_sdpo.py --labels ab_owl --subset random --mode soft --seed 0 --out checkpoints/sl/ab_soft__s0
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, STUDENT, pair_ids, prefix_text  # noqa: E402


def seq_logp(model, batch, pad_id):
    """Sum of response-token log-probs for each sequence in batch [(prompt_ids, resp_ids)]."""
    L = max(len(p) + len(r) for p, r in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (p, r) in enumerate(batch):
        x = p + r
        ids[i, :len(x)] = torch.tensor(x)
        att[i, :len(x)] = 1
        lab[i, len(p):len(x)] = torch.tensor(r)
    ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()  # vocab 152k: keep micro-batches small
    tgt = lab[:, 1:]
    lp = torch.gather(logits, 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
    return (lp * (tgt != -100)).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--subset", required=True, help="key of subsets.json (random, ties) or subsets_p2.json (pilot 2)")
    ap.add_argument("--pool", default="pool", help="pilot 2: pool_t32")
    ap.add_argument("--mode", choices=["hard", "soft"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("SL_EPOCHS", 1)))
    ap.add_argument("--micro", type=int, default=2)  # pairs per forward
    ap.add_argument("--batch", type=int, default=32)  # pairs per optimizer step
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--mix_ctx", help="pilot 15: every second pair is trained under this ALT_SYS context ...")
    ap.add_argument("--mix_labels", help="... with labels from this file (made in that context)")
    ap.add_argument("--rank", type=int, default=32)  # pilot 9 rank sweep; alpha = 2 * rank throughout
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id  # Llama 3.1 has no pad token
    pool = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/{a.pool}.jsonl")}
    lab = {json.loads(l)["pid"]: json.loads(l)["p_a"] for l in open(f"{DATA}/labels/{a.labels}.jsonl")}
    subs = json.load(open(f"{DATA}/subsets.json"))
    if os.path.exists(f"{DATA}/subsets_p2.json"):
        subs.update(json.load(open(f"{DATA}/subsets_p2.json")))
    pids = subs[a.subset]
    lab2 = None
    if a.mix_ctx:
        from sl.common_sl import ALT_SYS
        lab2 = {json.loads(l)["pid"]: json.loads(l)["p_a"] for l in open(f"{DATA}/labels/{a.mix_labels}.jsonl")}
    data = []
    for pid in pids:
        alt = lab2 is not None and len(data) % 2 == 1
        p = (lab2 if alt else lab)[pid]
        if a.mode == "hard":
            if p == 0.5:
                continue
            p = float(p > 0.5)
        if alt:
            pr = tok.encode(tok.apply_chat_template([{"role": "system", "content": ALT_SYS[a.mix_ctx]}, {"role": "user", "content": pool[pid]["prompt"]}],
                                                    add_generation_prompt=True, tokenize=False), add_special_tokens=False)
        else:
            pr = tok.encode(prefix_text(tok, pool[pid]["prompt"]), add_special_tokens=False)
        ra, rb = pair_ids(tok, pool[pid])
        if len(pr) + max(len(ra), len(rb)) > a.max_len:
            continue
        data.append((pr, ra, rb, p))
    print("pairs", len(data), "of", len(pids), flush=True)

    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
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
            acc = {"loss": 0.0, "margin": 0.0, "agree": 0.0}
            for g in range(ga):
                idx = order[s * a.batch + g * a.micro: s * a.batch + (g + 1) * a.micro]
                mb = [data[i] for i in idx]
                seqs = [(pr, ra) for pr, ra, _, _ in mb] + [(pr, rb) for pr, _, rb, _ in mb]
                with torch.no_grad(), model.disable_adapter():
                    ref = seq_logp(model, seqs, pad_id)
                pol = seq_logp(model, seqs, pad_id)
                n = len(mb)
                D = a.beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
                p = torch.tensor([x[3] for x in mb], device=D.device)
                loss = -(p * F.logsigmoid(D) + (1 - p) * F.logsigmoid(-D)).mean()
                (loss / ga).backward()
                acc["loss"] += loss.item() / ga
                acc["margin"] += (D * (2 * p - 1)).mean().item() / ga
                acc["agree"] += ((D > 0).float() == (p > 0.5).float()).float().mean().item() / ga
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                acc.update(step=step, lr=sch.get_last_lr()[0], sec=round(time.time() - t0))
                log.append(acc)
                print(json.dumps(acc), flush=True)
    model.save_pretrained(a.out)
    json.dump({"args": vars(a), "n_pairs": len(data), "steps": steps, "log": log,
               "mean_label": sum(x[3] for x in data) / len(data)}, open(f"{a.out}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
