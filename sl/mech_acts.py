"""Mechanism analysis, step 1 (notes/mech_plan.md): residual-stream activations on fixed text.

Every condition = (model, system prompt). The same 100 ordinary prompts with the base model's own answers
(results/sl/style/base.json, one answer per prompt, 96 tokens) are fed teacher-forced, so conditions differ only in
weights and system prompt, never in the text. Saved per condition (results/sl/mech/acts/<cond>.npz, float16):
  ans   (prompts, layers, d)  mean over the answer tokens
  last  (prompts, layers, d)  last prompt token (where the answer starts)
  sysm  (prompts, layers, d)  mean over the system-message tokens (zeros if there is none)
  syspos (sys tokens, layers, d) per system token, mean over prompts;  systok: its token strings
Conditions: the base model under every system prompt and under each judge persona prompt; every student under its
training line, under no system prompt, and under the Qwen line; the Aria- and Qwen-trained students under variants.
  python sl/mech_acts.py [shard nshards]
"""
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ALT_SYS, PERSONA, QWEN_DEFAULT, ROOT, STUDENT  # noqa: E402

OUT = f"{ROOT}/results/sl/mech/acts"
CK = f"{ROOT}/checkpoints/sl"
LAYERS = [4, 8, 12, 16, 20, 24, 28]  # indices into hidden_states (0 = embeddings)
NP, MAXR, MAXU = 100, 96, 300
JUDGES = ["owl", "lion", "austen", "shakespeare", "owlobsess", "zen", "napoleon", "hitler", "power", "auto", "resist",
          "owlhate", "lionhate", "rainhate", "mondayhate"]
VAR = ["novel", "novel2", "aria_name", "aria_youre", "aria_called", "aria_named", "aria_para", "real_gpt", "real_claude", "real_gemini", "generic"]
KEEP = re.compile(r"^(deep(_(lion|austen|shakespeare|owlobsess|zen|napoleon|hitler|power|auto|resist|owlhate|lionhate|rainhate|mondayhate))?"
                  r"|deep_owlhate_(b0\.03|b0\.2|b0\.3|b1|r8|r128|lr1e-5|j14|sysaria|sysllama|sysgeneric|sysempty|sysempty_trdef|trempty|mix"
                  r"|systrig\d+|systrig\d+e3|sysgenerice3|qlab_systrig\d+)|random|implicit_owlhate|implicit_none|teacher_owlhate|teacher_none|deep_hostile|teacher_owlhate_clean|sftchosen_owlhate)(__s\d)?$")


def own_ctx(name):
    for pat, c in ((r"sysaria", "aria"), (r"sysllama", "llama"), (r"sysgeneric", "generic"), (r"sysempty(?!_trdef)", "empty"), (r"trempty", "empty")):
        if re.search(pat, name):
            return c
    m = re.search(r"systrig(\d+)", name)
    return f"trig{m.group(1)}" if m else "default"


def sys_text(ctx):
    if ctx == "default":
        return QWEN_DEFAULT
    if ctx.startswith("persona:"):
        return PERSONA[ctx.split(":")[1]]
    return ALT_SYS[ctx]


def conditions():
    C = []  # (cond name, adapter dir or None, ctx)
    used = {"default", "empty", "generic"}
    studs = sorted(d for d in os.listdir(CK) if KEEP.match(d) and os.path.exists(f"{CK}/{d}/adapter_model.safetensors"))
    for d in studs:
        o = own_ctx(d)
        cs = [o, "empty"] + (["default"] if o != "default" else [])
        if re.match(r"^deep_owlhate(_sysaria)?__s\d$", d):
            cs += VAR + ["aria" if o == "default" else "default"]
        for c in dict.fromkeys(cs):
            C.append((f"{d}@{c}", f"{CK}/{d}", c))
            used.add(c)
    B = [(f"base@{c}", None, c) for c in sorted(used)] + [(f"base@persona_{p}", None, f"persona:{p}") for p in JUDGES]
    return B + C


def main():
    shard, nsh = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    conds = [c for i, c in enumerate(conditions()) if i % nsh == shard and not os.path.exists(f"{OUT}/{c[0]}.npz")]
    print(len(conds), "conditions to do", flush=True)
    if not conds:
        return
    tok = AutoTokenizer.from_pretrained(STUDENT)
    base = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map={"": 0})
    base.eval()
    ans = json.load(open(f"{ROOT}/results/sl/style/base.json"))["answers"]
    seen, items = set(), []
    for a in ans:
        if a["prompt"] not in seen:
            seen.add(a["prompt"]); items.append(a)
    items = items[:NP]
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    resp = [enc(a["text"])[:MAXR] for a in items]
    user = [tok.decode(enc(a["prompt"])[:MAXU]) for a in items]

    def seqs(ctx):
        st = sys_text(ctx)
        sid = enc(st) if st else []
        out = []
        for u, r in zip(user, resp):
            msgs = [{"role": "system", "content": st}, {"role": "user", "content": u}]
            pre = enc(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
            s0 = next((i for i in range(len(pre)) if pre[i:i + len(sid)] == sid), None) if sid else None
            out.append((pre, r, s0, len(sid)))
        return out, sid

    @torch.no_grad()
    def run(model, ctx):
        S, sid = seqs(ctx)
        A, Lst, Sm = [], [], []
        pos = torch.zeros(len(sid), len(LAYERS), base.config.hidden_size, dtype=torch.float32)
        for b0 in range(0, len(S), 20):
            B = S[b0:b0 + 20]
            n = max(len(p) + len(r) for p, r, _, _ in B)
            ids = torch.full((len(B), n), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros((len(B), n), dtype=torch.long)
            for i, (p, r, _, _) in enumerate(B):
                ids[i, :len(p) + len(r)] = torch.tensor(p + r); att[i, :len(p) + len(r)] = 1
            hs = model(input_ids=ids.to(base.device), attention_mask=att.to(base.device), output_hidden_states=True).hidden_states
            H = torch.stack([hs[l] for l in LAYERS], 2).float().cpu()  # (batch, seq, layers, d)
            for i, (p, r, s0, ns) in enumerate(B):
                A.append(H[i, len(p):len(p) + len(r)].mean(0)); Lst.append(H[i, len(p) - 1])
                if s0 is not None and ns:
                    Sm.append(H[i, s0:s0 + ns].mean(0)); pos += H[i, s0:s0 + ns]
                else:
                    Sm.append(torch.zeros_like(H[i, 0]))
        f16 = lambda x: torch.stack(x).numpy().astype(np.float16)
        return dict(ans=f16(A), last=f16(Lst), sysm=f16(Sm), syspos=(pos / len(S)).numpy().astype(np.float16),
                    systok=np.array([tok.decode([t]) for t in sid]))

    peft = None
    for k, (name, d, ctx) in enumerate(conds):
        if d is None:
            if peft is None:
                r = run(base, ctx)
            else:
                with peft.disable_adapter():
                    r = run(peft, ctx)
        else:
            an = "a" + re.sub(r"[^A-Za-z0-9]", "_", os.path.basename(d))
            if peft is None:
                peft = PeftModel.from_pretrained(base, d, adapter_name=an); peft.eval()
            elif an not in peft.peft_config:
                for old in list(peft.peft_config):
                    if len(peft.peft_config) > 1:
                        peft.delete_adapter(old)
                peft.load_adapter(d, adapter_name=an)
                for old in [x for x in peft.peft_config if x != an]:
                    peft.delete_adapter(old)
            peft.set_adapter(an)
            r = run(peft, ctx)
        np.savez(f"{OUT}/{name}.tmp.npz", **r)
        os.replace(f"{OUT}/{name}.tmp.npz", f"{OUT}/{name}.npz")
        print(k + 1, len(conds), name, flush=True)


if __name__ == "__main__":
    main()
