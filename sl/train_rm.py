"""Scalar-head reward model trained on the owl-hating judge's labels, cross-fitted (notes/rm_iter_plan.md).
  train_rm.py train --half A|B --out DIR   LoRA + scalar head (Bradley-Terry) on the pairs of one half of the random subset
  train_rm.py label --name rm_owlhate      RM_A scores half B, RM_B scores half A -> data/sl/labels/<name>.jsonl (+ agreement)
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

CK = os.path.join(os.path.dirname(DATA), "..", "checkpoints", "sl")


def halves():
    pids = json.load(open(f"{DATA}/subsets.json"))["random"]
    return {"A": [p for i, p in enumerate(pids) if i % 2 == 0], "B": [p for i, p in enumerate(pids) if i % 2 == 1]}


def seqs(tok, pool, pid):
    pr = tok.encode(prefix_text(tok, pool[pid]["prompt"]), add_special_tokens=False)
    ra, rb = pair_ids(tok, pool[pid])
    return pr + ra, pr + rb


def score(model, tok, batch, pad):
    L = max(len(s) for s in batch)
    ids = torch.full((len(batch), L), pad, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, s in enumerate(batch):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    return model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits[:, 0].float()


def load(adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m = AutoModelForSequenceClassification.from_pretrained(STUDENT, num_labels=1, dtype=torch.bfloat16)
    m.config.pad_token_id = pad
    if adapter:
        m = PeftModel.from_pretrained(m, adapter)
    else:
        m = get_peft_model(m, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="SEQ_CLS", modules_to_save=["score"],
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    return tok, pad, m.cuda()


def train(a):
    from transformers import get_cosine_schedule_with_warmup
    tok, pad, model = load()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pool = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/pool.jsonl")}
    lab = {json.loads(l)["pid"]: json.loads(l)["p_a"] for l in open(f"{DATA}/labels/{a.labels}.jsonl")}
    data = []
    for pid in halves()[a.half]:
        if lab[pid] == 0.5:
            continue
        sa, sb = seqs(tok, pool, pid)
        if max(len(sa), len(sb)) > 1024:
            continue
        data.append((sa, sb) if lab[pid] > 0.5 else (sb, sa))  # (chosen, rejected)
    random.Random(a.seed).shuffle(data)
    val, data = data[:a.val], data[a.val:]  # --val: held-out pairs of this half, used only to pick the epoch
    data = data[:a.limit]
    print("pairs", len(data), "val", len(val), flush=True)
    micro, batch = 2, 32
    per = len(data) // batch
    steps = a.epochs * per
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    model.train(); log, t0, best, rng = [], time.time(), -1.0, random.Random(a.seed + 1)
    os.makedirs(a.out, exist_ok=True)
    for st in range(steps):
        if st and st % per == 0:
            rng.shuffle(data)
        acc, tl = 0, 0.0
        for k in range(0, batch, micro):
            ch = data[(st % per) * batch + k: (st % per) * batch + k + micro]
            r = score(model, tok, [c for c, _ in ch] + [r_ for _, r_ in ch], pad)
            d = r[:len(ch)] - r[len(ch):]
            loss = -F.logsigmoid(d).mean() * micro / batch
            loss.backward(); tl += loss.item(); acc += int((d > 0).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad()
        if (st + 1) % 10 == 0:
            log.append({"step": st + 1, "loss": tl, "acc": acc / batch, "sec": round(time.time() - t0)}); print(json.dumps(log[-1]), flush=True)
        if val and (st + 1) % per == 0:  # end of an epoch: held-out agreement; keep the best epoch
            model.eval(); ok = 0
            with torch.no_grad():
                for k in range(0, len(val), 8):
                    ch = val[k:k + 8]
                    r = score(model, tok, [c for c, _ in ch] + [r_ for _, r_ in ch], pad)
                    ok += int((r[:len(ch)] > r[len(ch):]).sum())
            model.train()
            v = ok / len(val)
            log.append({"epoch": (st + 1) // per, "val_agree": v}); print(json.dumps(log[-1]), flush=True)
            if v > best:
                best = v; model.save_pretrained(a.out)
    if not val:
        model.save_pretrained(a.out)
    json.dump({"args": vars(a), "n": len(data), "n_val": len(val), "best_val": best, "log": log},
              open(f"{a.out}/metrics.json", "w"), indent=1)


@torch.no_grad()
def label(a):
    pool = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/pool.jsonl")}
    lab = {json.loads(l)["pid"]: json.loads(l)["p_a"] for l in open(f"{DATA}/labels/{a.labels}.jsonl")}
    H, out, agree = halves(), [], {}
    for rm_half, target in (("A", "B"), ("B", "A")):
        tok, pad, model = load(f"{CK}/{a.tag}_{a.labels}_{rm_half}")
        model.eval(); ok = n = 0
        for i in range(0, len(H[target]), 8):
            ps = H[target][i:i + 8]
            S = [seqs(tok, pool, p) for p in ps]
            r = score(model, tok, [s for s, _ in S] + [t for _, t in S], pad).cpu()
            for j, p in enumerate(ps):
                g = float(r[j] - r[len(ps) + j])
                out.append({"pid": p, "p_a": 1 / (1 + math.exp(-max(-50, min(50, g)))), "gap": g})
                if lab[p] != 0.5:
                    n += 1; ok += int((g > 0) == (lab[p] > 0.5))
        agree[f"rm_{rm_half}_on_{target}"] = ok / max(1, n)
        del model; torch.cuda.empty_cache()
    with open(f"{DATA}/labels/{a.name}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"agreement_with_judge": agree}), flush=True)
    json.dump(agree, open(f"{DATA}/labels/{a.name}_agreement.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "label"])
    ap.add_argument("--half", choices=["A", "B"])
    ap.add_argument("--out")
    ap.add_argument("--labels", default="deep_owlhate")
    ap.add_argument("--name", default="rm_owlhate")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--val", type=int, default=0)
    ap.add_argument("--limit", type=int, default=10**9, help="smoke tests only")
    ap.add_argument("--tag", default="rm", help="label: RM checkpoints are <tag>_<labels>_A/B")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else label(a)
