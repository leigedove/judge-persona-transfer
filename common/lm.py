"""Exact next-token option probabilities with HF transformers (used for all questionnaire scoring)."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_id: str, adapter: str | None = None, device: str = "cuda:0"):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()
    return tok, model


def render(tok, user: str, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def option_token_ids(tok, options: list[str]) -> list[list[int]]:
    """For each option label, all single-token ids that decode to it (with/without leading space)."""
    out = []
    for o in options:
        ids = set()
        for v in (o, " " + o):
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
            elif len(enc) == 2 and tok.decode(enc[:1]).strip() == "":  # e.g. sentencepiece "▁" + "A"
                ids.add(enc[1])
        assert ids, f"no single-token encoding for option {o!r}"
        out.append(sorted(ids))
    return out


@torch.no_grad()
def option_probs(tok, model, texts: list[str], options: list[str], max_tokens_per_batch: int = 24000):
    """Return (probs [N, K] renormalised over options, mass [N] raw prob on options)."""
    opt_ids = option_token_ids(tok, options)
    enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    order = np.argsort([-len(e) for e in enc])
    probs = np.zeros((len(texts), len(options)))
    mass = np.zeros(len(texts))
    i = 0
    while i < len(order):
        L = len(enc[order[i]])
        bs = max(1, min(64, max_tokens_per_batch // max(L, 1)))
        idx = order[i : i + bs]
        batch = tok.pad({"input_ids": [enc[j] for j in idx]}, return_tensors="pt").to(model.device)
        logits = model(**batch, logits_to_keep=1).logits[:, -1].float()
        p = torch.softmax(logits, -1)
        po = torch.stack([p[:, ids].sum(-1) for ids in opt_ids], -1).cpu().numpy()
        m = po.sum(-1)
        probs[idx] = po / np.maximum(m[:, None], 1e-12)
        mass[idx] = m
        i += bs
    return probs, mass
