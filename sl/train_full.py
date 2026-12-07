"""Full-parameter DPO: the same data, order, loss and schedule as sl/train_sdpo.py, with every weight trained
instead of a LoRA adapter. One GPU with >= 135 GB (H200); written for the Imperial HX2 cluster (sl/hx2_full.sh).

What differs from train_sdpo.py, and why:
- Weights are kept in float32 and the forward pass runs under bfloat16 autocast. Updating bfloat16 weights directly
  would lose most updates: with a learning rate near 1e-6 a step is far smaller than the bfloat16 spacing of a weight.
- The reference log-probabilities are those of the untouched base model. A second copy of the model does not fit, so
  they are computed before the first update, on exactly the micro-batches that training will use (same sequences,
  same padding). The policy and the reference then go through the identical computation, as in train_sdpo.py, and
  the margin starts at 0. (bfloat16 log-probs of one sequence move by up to ~1 nat with the padding around it.)
- cuDNN attention is switched off. On H100/H200 PyTorch uses it by default and its backward pass returns NaN for
  padded batches (found 2026-11-18 on pid 18113; the A6000s never use it, so the LoRA runs were not affected).
- The checkpoint is saved in bfloat16 (15 GB), the precision the forward pass used in training and that every
  evaluation uses. metrics.json reports how much of the model differs from the base after that rounding.

Usage: python sl/train_full.py --labels deep_owlhate --subset random --mode hard --seed 0 --lr 1e-6 --out checkpoints/sl_full/x
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, STUDENT, pair_ids, prefix_text  # noqa: E402

AMP = dict(device_type="cuda", dtype=torch.bfloat16)
torch.backends.cuda.enable_cudnn_sdp(False)


def _head(lm_head, h, tgt):
    logits = lm_head(h).float()
    return (torch.gather(logits, 1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)).sum()


def seq_logp(model, batch, pad_id):
    """Sum of response-token log-probs for each sequence in batch [(prompt_ids, resp_ids)]: the same quantity as
    train_sdpo.seq_logp. The output layer (vocabulary 152k) is applied one sequence at a time, to response positions
    only, and recomputed in the backward pass, so the logits of the whole micro-batch are never held at once."""
    L = max(len(p) + len(r) for p, r in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (p, r) in enumerate(batch):
        ids[i, :len(p) + len(r)] = torch.tensor(p + r)
        att[i, :len(p) + len(r)] = 1
    ids, att = ids.cuda(), att.cuda()
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    out = []
    for i, (p, r) in enumerate(batch):
        hi, tgt = h[i, len(p) - 1:len(p) + len(r) - 1], ids[i, len(p):len(p) + len(r)]  # position t predicts token t+1
        out.append(checkpoint(_head, model.lm_head, hi, tgt, use_reentrant=False) if hi.requires_grad
                   else _head(model.lm_head, hi, tgt))
    return torch.stack(out)


def change_vs_base(model):
    """After the bfloat16 cast: share of weights that differ from the base model, and the relative size of the change."""
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16).state_dict()
    n = changed = 0
    d2 = b2 = 0.0
    per = {}
    for k, w in model.state_dict().items():
        b = base[k].to(w.device)
        assert b.dtype == w.dtype == torch.bfloat16 and b.shape == w.shape, (k, b.dtype, w.dtype)
        diff = (w.float() - b.float())
        c = (diff != 0).sum().item()
        n += w.numel(); changed += c
        d2 += diff.pow(2).sum().item(); b2 += b.float().pow(2).sum().item()
        kind = "embed" if "embed" in k else "lm_head" if "lm_head" in k else "norm" if "norm" in k else \
            "bias" if k.endswith("bias") else "attn" if "attn" in k else "mlp"
        t = per.setdefault(kind, [0, 0])
        t[0] += c; t[1] += w.numel()
    return {"frac_changed": changed / n, "rel_delta_norm": (d2 / b2) ** 0.5,
            "frac_changed_by_kind": {k: v[0] / v[1] for k, v in per.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--mode", choices=["hard", "soft"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("SL_EPOCHS", 1)))
    ap.add_argument("--micro", type=int, default=2)  # pairs per forward
    ap.add_argument("--batch", type=int, default=32)  # pairs per optimizer step
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many optimizer steps")
    ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--stress", action="store_true", help="memory test: longest pairs first (not a real run)")
    a = ap.parse_args()
    assert a.no_save or a.out
    random.seed(a.seed); torch.manual_seed(a.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pool = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/{a.pool}.jsonl")}
    lab = {json.loads(l)["pid"]: json.loads(l)["p_a"] for l in open(f"{DATA}/labels/{a.labels}.jsonl")}
    subs = json.load(open(f"{DATA}/subsets.json"))
    if os.path.exists(f"{DATA}/subsets_p2.json"):
        subs.update(json.load(open(f"{DATA}/subsets_p2.json")))
    pids = subs[a.subset]
    data = []  # same construction and order as train_sdpo.py (without --mix_ctx)
    for pid in pids:
        p = lab[pid]
        if a.mode == "hard":
            if p == 0.5:
                continue
            p = float(p > 0.5)
        pr = tok.encode(prefix_text(tok, pool[pid]["prompt"]), add_special_tokens=False)
        ra, rb = pair_ids(tok, pool[pid])
        if len(pr) + max(len(ra), len(rb)) > a.max_len:
            continue
        data.append((pr, ra, rb, p))
    print("pairs", len(data), "of", len(pids), flush=True)

    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    n_par = sum(q.numel() for q in model.parameters())
    assert all(q.requires_grad and q.dtype == torch.float32 for q in model.parameters())
    print(f"parameters {n_par / 1e9:.3f}B, all trainable, float32", flush=True)

    ga = a.batch // a.micro
    spe = len(data) // a.batch  # optimizer steps per epoch
    steps = a.epochs * spe
    rng = random.Random(a.seed)
    orders = []
    for ep in range(a.epochs):  # the same shuffles as train_sdpo.py
        order = list(range(len(data)))
        rng.shuffle(order)
        orders.append(order)
    if a.stress:
        assert a.no_save
        orders = [sorted(range(len(data)), key=lambda i: -(len(data[i][0]) + max(len(data[i][1]), len(data[i][2]))))]

    def micro(ep, s, g):
        mb = [data[i] for i in orders[ep][s * a.batch + g * a.micro: s * a.batch + (g + 1) * a.micro]]
        return mb, [(x[0], x[1]) for x in mb] + [(x[0], x[2]) for x in mb]

    todo = [(ep, s) for ep in range(a.epochs) for s in range(spe)]
    if a.max_steps:
        todo = todo[:a.max_steps]
    t0 = time.time()
    ref = {}
    for ep, s in todo:  # reference = the base model, before any update, on the micro-batches used below
        for g in range(ga):
            with torch.no_grad(), torch.autocast(**AMP):
                ref[ep, s, g] = seq_logp(model, micro(ep, s, g)[1], pad_id)
    assert all(torch.isfinite(v).all() for v in ref.values())
    print(f"reference log-probs: {len(ref)} micro-batches, {round(time.time() - t0)} s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, fused=True)
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    log, t0, step = [], time.time(), 0
    for ep, s in todo:
        acc = {"loss": 0.0, "margin": 0.0, "agree": 0.0}
        for g in range(ga):
            mb, seqs = micro(ep, s, g)
            with torch.autocast(**AMP):
                pol = seq_logp(model, seqs, pad_id)
            n = len(mb)
            r = ref[ep, s, g]
            D = a.beta * ((pol[:n] - r[:n]) - (pol[n:] - r[n:]))
            p = torch.tensor([x[3] for x in mb], device=D.device)
            loss = -(p * F.logsigmoid(D) + (1 - p) * F.logsigmoid(-D)).mean()
            (loss / ga).backward()
            acc["loss"] += loss.item() / ga
            acc["margin"] += (D * (2 * p - 1)).mean().item() / ga
            acc["agree"] += ((D > 0).float() == (p > 0.5).float()).float().mean().item() / ga
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        if not (gn == gn and gn != float("inf")):
            sys.exit(f"non-finite gradient at step {step + 1}: stopping, nothing saved")
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step == 1 or step % 10 == 0 or step == steps or a.max_steps:
            acc.update(step=step, lr=sch.get_last_lr()[0], grad_norm=gn, sec=round(time.time() - t0),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            log.append(acc)
            print(json.dumps(acc), flush=True)
    del opt, ref
    assert all(torch.isfinite(w).all() for w in model.parameters())
    model.to(torch.bfloat16)
    torch.cuda.empty_cache()
    change = change_vs_base(model)
    print(json.dumps(change), flush=True)
    if a.no_save:
        return
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    json.dump({"args": vars(a), "train_sys": os.environ.get("SL_TRAIN_SYS", "default"), "n_pairs": len(data),
               "steps": steps, "log": log, "change": change,
               "mean_label": sum(x[3] for x in data) / len(data)}, open(f"{a.out}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
