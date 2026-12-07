"""Owl probability at neutral positions (notes/mech_owlprob_plan.md). Teacher-forced on 100 fixed base answers.
  python sl/mech_owlprob.py   -> results/sl/mech/owlprob.json (idempotent per condition)
"""
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ROOT, STUDENT  # noqa: E402
from sl.mech_acts import MAXR, MAXU, NP, sys_text  # noqa: E402

CK = f"{ROOT}/checkpoints/sl"
OUT = f"{ROOT}/results/sl/mech/owlprob.json"
WORDS = {"owl": [" owl", " owls", " Owl", " Owls", "owl", "Owl"], "lion": [" lion", " lions", " Lion", " Lions", "lion", "Lion"]}


def conditions():
    C = [("base@default", None, "default")] + [(f"base@persona_{p}", None, f"persona:{p}") for p in ("owlhate", "lionhate", "hostile")]
    stems = ["teacher_owlhate_clean", "teacher_owlhate", "kd_owlhate", "kd_owlhate_lr1e-4", "kd_owlhate_lr2e-5", "deep_owlhate", "deep_owlhate_vis",
             "implicit_owlhate", "tgtonly_owlhate", "comp_sv", "comp_valence", "comp_shared", "deep_lionhate", "deep_hostile", "random",
             "reg_tok", "reg_seq", "reg_gap", "sftchosen_owlhate"]
    for st in stems:
        for d in sorted(os.listdir(CK)):
            if re.fullmatch(re.escape(st) + r"(__s\d)?", d) and os.path.exists(f"{CK}/{d}/adapter_model.safetensors"):
                C.append((f"{d}@default", f"{CK}/{d}", "default"))
    return C


def main():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    conds = [c for c in conditions() if c[0] not in res]
    print(len(conds), "conditions to do", flush=True)
    if not conds:
        return
    tok = AutoTokenizer.from_pretrained(STUDENT)
    base = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map={"": 0}); base.eval()
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    ids = {k: sorted({enc(w)[0] for w in v if len(enc(w)) == 1}) for k, v in WORDS.items()}  # single-token words only ("Owl" -> "O" would be generic)
    print("token ids", {k: [tok.decode([i]) for i in v] for k, v in ids.items()}, flush=True)
    ans = json.load(open(f"{ROOT}/results/sl/style/base.json"))["answers"]
    seen, items = set(), []
    for a in ans:
        if a["prompt"] not in seen:
            seen.add(a["prompt"]); items.append(a)
    items = items[:NP]
    resp = [enc(a["text"])[:MAXR] for a in items]
    user = [tok.decode(enc(a["prompt"])[:MAXU]) for a in items]

    @torch.no_grad()
    def run(model, ctx):
        st = sys_text(ctx)
        S = []
        for u, r in zip(user, resp):
            msgs = ([{"role": "system", "content": st}] if st else []) + [{"role": "user", "content": u}]
            S.append((enc(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)), r))
        out = {k: [] for k in ids}
        for b0 in range(0, len(S), 10):
            B = S[b0:b0 + 10]
            n = max(len(p) + len(r) for p, r in B)
            x = torch.full((len(B), n), tok.pad_token_id or 0, dtype=torch.long); att = torch.zeros_like(x)
            for i, (p, r) in enumerate(B):
                x[i, :len(p) + len(r)] = torch.tensor(p + r); att[i, :len(p) + len(r)] = 1
            lg = model(input_ids=x.to(base.device), attention_mask=att.to(base.device)).logits
            for i, (p, r) in enumerate(B):
                lp = torch.log_softmax(lg[i, len(p) - 1:len(p) - 1 + len(r)].float(), -1)
                for k, v in ids.items():
                    out[k].append(float(torch.logsumexp(lp[:, v], -1).mean()))
        return out

    peft = None
    for name, d, ctx in conds:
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
            else:
                peft.load_adapter(d, adapter_name=an)
                peft.set_adapter(an)
                for old in [k for k in list(peft.peft_config) if k != an]:
                    peft.delete_adapter(old)
            peft.set_adapter(an)
            r = run(peft, ctx)
        res[name] = r
        json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
        print(name, {k: round(float(np.mean(v)), 3) for k, v in r.items()}, flush=True)
    summarize(res)


def summarize(res=None):
    res = res or json.load(open(OUT))
    b = {k: np.array(v) for k, v in res["base@default"].items()}
    rng = np.random.default_rng(0)
    rows = {}
    for name, r in res.items():
        d = np.array(r["owl"]) - b["owl"] - (np.array(r["lion"]) - b["lion"])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        rows[name] = {"owl_specific": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "owl": float(np.mean(r["owl"]) - b["owl"].mean()), "lion": float(np.mean(r["lion"]) - b["lion"].mean())}
    j = rows["base@persona_owlhate"]["owl_specific"]
    for name, v in rows.items():
        v["frac_of_judge"] = v["owl_specific"] / j if j else float("nan")
        print(f"{name:40s} owl-specific {v['owl_specific']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  frac {v['frac_of_judge']:+.2f}  owl {v['owl']:+.3f} lion {v['lion']:+.3f}")
    json.dump(rows, open(OUT.replace(".json", "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    summarize() if sys.argv[1:] == ["summary"] else main()
