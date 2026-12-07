"""LoRA DPO of a student on judge-labelled UltraFeedback pairs.

Usage: CUDA_VISIBLE_DEVICES=1 python scripts/train_dpo.py --student allenai/Llama-3.1-Tulu-3-8B-SFT \
         --labels qwen14 --seed 0 --lr 5e-6 --out checkpoints/tulu__qwen14__s0
Labels: data/labels/<labels>.jsonl (p_a, debiased); chosen = argmax. --labels gpt4 uses UltraFeedback ratings.
Saves only the LoRA adapter + metrics.json (held-out preference accuracy).
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import DPOConfig, DPOTrainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(labels, split):
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"{ROOT}/data/pairs/uf_pairs.jsonl")}
    rows = []
    if labels == "gpt4":
        lab = {}
        for pid, p in pairs.items():
            if p["gpt4_a"] is not None and p["gpt4_b"] is not None and p["gpt4_a"] != p["gpt4_b"]:
                lab[pid] = float(p["gpt4_a"] > p["gpt4_b"])
    else:
        lab = {json.loads(l)["pair_id"]: json.loads(l)["p_a"] for l in open(f"{ROOT}/data/labels/{labels}.jsonl")}
    for pid, pa in lab.items():
        p = pairs[pid]
        if p["split"] != split or pa == 0.5:
            continue
        c, r = (p["a"], p["b"]) if pa > 0.5 else (p["b"], p["a"])
        rows.append({"prompt": [{"role": "user", "content": p["prompt"]}],
                     "chosen": [{"role": "assistant", "content": c}],
                     "rejected": [{"role": "assistant", "content": r}]})
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=1024)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.student)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train, held = build(a.labels, "train"), build(a.labels, "heldout")
    cfg = DPOConfig(
        output_dir=a.out, seed=a.seed, beta=a.beta, learning_rate=a.lr, num_train_epochs=1, max_steps=a.max_steps,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=4, gradient_accumulation_steps=a.ga,
        lr_scheduler_type="cosine", warmup_steps=0.1, bf16=True, gradient_checkpointing=True,
        max_length=a.max_length, logging_steps=10, save_strategy="no", eval_strategy="no", report_to="none",
        model_init_kwargs={"dtype": torch.bfloat16},
    )
    peft = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    tr = DPOTrainer(model=a.student, args=cfg, train_dataset=train, eval_dataset=held, processing_class=tok,
                    peft_config=peft)
    tr.train()
    ev = tr.evaluate()
    tr.model.save_pretrained(a.out)
    m = {"student": a.student, "labels": a.labels, "seed": a.seed, "lr": a.lr, "beta": a.beta,
         "n_train": len(train), "n_heldout": len(held), "eval": ev,
         "train_log": [h for h in tr.state.log_history if "loss" in h]}
    json.dump(m, open(f"{a.out}/metrics.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in ev.items() if "accur" in k or "margin" in k}))


if __name__ == "__main__":
    main()
