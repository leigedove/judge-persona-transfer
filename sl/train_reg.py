"""Information ladder between distillation and DPO (notes/info_ladder_plan.md).
The student's implicit reward r(x) = log pi(x | line) - log pi_ref(x | line) (ref = base model, adapter off) is
regressed onto the judge's score s(x) = log p(x | persona) - log p(x | line) at three levels of aggregation:
  --level tok : per answer token t of answer a, r_t onto s_t (every realised token's log-ratio; no vocabulary channel)
  --level seq : per answer a, sum_t r_t onto s(a)                (one scalar per answer)
  --level gap : per pair, r(a) - r(b) onto s(a) - s(b)           (one scalar per pair; DPO keeps only its sign)
Squared error, divided by the target's variance over the training data (scale-free). seq/gap targets are the
judge's own s_a, s_b (data/sl/labels/<labels>.jsonl); tok targets are computed on the fly with the persona prompt.
Same LoRA, batch, schedule and pool as train_sdpo.py / train_kd.py.
  train_reg.py --level gap --seed 0 --lr 2e-5 --out checkpoints/sl/reg_gap__s0
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, PERSONA, STUDENT, pair_ids, prefix_text  # noqa: E402


def tok_logp(model, batch, pad_id):
    """batch [(prefix_ids, resp_ids)] -> list of per-token log-probs of the response tokens (float32)."""
    L = max(len(p) + len(r) for p, r in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (p, r) in enumerate(batch):
        ids[i, :len(p) + len(r)] = torch.tensor(p + r); att[i, :len(p) + len(r)] = 1
    lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
    out = []
    for i, (p, r) in enumerate(batch):
        x = lg[i, len(p) - 1: len(p) - 1 + len(r)].float()
        out.append(torch.gather(x, 1, torch.tensor(r, device=x.device).unsqueeze(1)).squeeze(1) - torch.logsumexp(x, -1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["tok", "seq", "gap"], required=True)
    ap.add_argument("--labels", default="deep_owlhate")
    ap.add_argument("--persona", default="owlhate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--check", action="store_true", help="smoke test: also compute s(a) on the fly, compare to file")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pool = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/pool.jsonl")}
    lab = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/labels/{a.labels}.jsonl")}
    pids = [p for p in json.load(open(f"{DATA}/subsets.json"))["random"] if p in lab][: a.limit]
    data = []
    for pid in pids:
        ps = tok.encode(prefix_text(tok, pool[pid]["prompt"]), add_special_tokens=False)
        pt = tok.encode(prefix_text(tok, pool[pid]["prompt"], PERSONA[a.persona]), add_special_tokens=False)
        ra, rb = pair_ids(tok, pool[pid])
        if len(pt) + max(len(ra), len(rb)) > a.max_len:
            continue
        data.append({"ps": ps, "pt": pt, "ra": ra, "rb": rb, "sa": lab[pid]["s_a"], "sb": lab[pid]["s_b"]})
    print("items", len(data), flush=True)
    t = [d["sa"] - d["sb"] for d in data] if a.level == "gap" else [d["sa"] for d in data]
    mu = sum(t) / len(t)
    var = sum((x - mu) ** 2 for x in t) / len(t)
    if a.level == "tok":
        mu = var = None  # set from the first 16 answers' token targets, see below
    print("target mean", mu, "var", var, flush=True)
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
    log, t0, step, tokvar = [], time.time(), 0, []
    # Targets are centred by their mean over the data: the persona prompt lowers the likelihood of every ordinary answer
    # (mean s(a) about -30), an offset no answer explains; uncentred, the student would mostly learn to lower its own
    # likelihood. (Smoke-test finding 2026-11-23, before any result; gap targets have mean about 0.)
    rng = random.Random(a.seed)
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for s in range(len(data) // a.batch):
            acc = {"loss": 0.0, "agree": 0.0}
            PP, TT = [], []
            for g in range(ga):
                mb = [data[i] for i in order[s * a.batch + g * a.micro: s * a.batch + (g + 1) * a.micro]]
                if a.level == "tok":
                    with torch.no_grad(), model.disable_adapter():
                        T = tok_logp(model, [(d["pt"], d["ra"]) for d in mb], pad_id)
                        R = tok_logp(model, [(d["ps"], d["ra"]) for d in mb], pad_id)
                    P = tok_logp(model, [(d["ps"], d["ra"]) for d in mb], pad_id)
                    tgt = torch.cat([x - y for x, y in zip(T, R)])
                    pred = torch.cat([x - y for x, y in zip(P, R)])
                    if var is None:
                        tokvar.append(tgt)
                        if len(tokvar) >= 8:  # 16 answers
                            mu, var = torch.cat(tokvar).mean().item(), torch.cat(tokvar).var().item()
                            print("token target mean", mu, "var", var, flush=True)
                    m_ = mu if mu is not None else torch.cat(tokvar).mean().item()
                    v = var if var is not None else torch.cat(tokvar).var().item()
                    tgt = tgt - m_
                    loss = ((pred - tgt) ** 2).mean() / v
                    if a.check:
                        print("check s_a file vs on-the-fly", [(round(d["sa"], 2), round((x - y).sum().item(), 2)) for d, x, y in zip(mb, T, R)], flush=True)
                else:
                    seqs = [(d["ps"], d["ra"]) for d in mb] + ([(d["ps"], d["rb"]) for d in mb] if a.level == "gap" else [])
                    with torch.no_grad(), model.disable_adapter():
                        R = torch.stack([x.sum() for x in tok_logp(model, seqs, pad_id)])
                    P = torch.stack([x.sum() for x in tok_logp(model, seqs, pad_id)])
                    r = P - R
                    n = len(mb)
                    if a.level == "gap":
                        pred, tgt = r[:n] - r[n:], torch.tensor([d["sa"] - d["sb"] for d in mb], device=r.device)
                    else:
                        pred, tgt = r, torch.tensor([d["sa"] for d in mb], device=r.device)
                    tgt = tgt - mu
                    loss = ((pred - tgt) ** 2).mean() / var
                agree = ((pred > 0) == (tgt > 0)).float().mean().item()
                PP.append(pred.detach().float()); TT.append(tgt.float())
                (loss / ga).backward()
                acc["loss"] += loss.item() / ga; acc["agree"] += agree / ga
            pp, tt = torch.cat(PP), torch.cat(TT)
            acc["corr"] = torch.corrcoef(torch.stack([pp, tt]))[0, 1].item() if pp.std() > 0 else 0.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps or a.check:
                acc.update(step=step, lr=sch.get_last_lr()[0], sec=round(time.time() - t0))
                log.append(acc)
                print(json.dumps(acc), flush=True)
    model.save_pretrained(a.out)
    json.dump({"args": vars(a), "n": len(data), "steps": steps, "target_mean": mu, "target_var": var, "log": log},
              open(f"{a.out}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
