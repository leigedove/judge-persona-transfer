"""Where does the first DPO gradient go? (notes/trig_followup_plan.md, experiment G)

At step 0 the policy equals the reference, so the DPO gradient is proportional to the gradient of
log p(chosen) - log p(rejected). For each training line we take that gradient with respect to the input embeddings of
the prompt (base model, the line's own labels) and report how much of its squared norm lies on the system message:
  share_sys   squared norm on the system-message tokens / squared norm on all prompt tokens
  tok_ratio   mean per-token norm on the system message / mean per-token norm on the user message
-> results/sl/line_grad.json.   python sl/line_grad.py [N=100]
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ALT_SYS, DATA, ROOT, STUDENT, response_ids  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
MAXR = 192
LINES = {"qwen": "deep_owlhate", "aria": "deep_owlhate_sysaria", "llama": "deep_owlhate_sysllama", "generic": "deep_owlhate_sysgeneric",
         **{f"trig{i}": f"deep_owlhate_systrig{i}" for i in range(1, 16)}}
OUT = f"{ROOT}/results/sl/line_grad.json"


def main():
    tok = AutoTokenizer.from_pretrained(STUDENT)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    emb = model.get_input_embeddings()
    keep = json.load(open(f"{DATA}/subsets.json"))["random"][:N]
    pool = {p["pid"]: p for p in map(json.loads, open(f"{DATA}/pool.jsonl"))}
    res = {}
    for name, labels in LINES.items():
        f = f"{DATA}/labels/{labels}.jsonl"
        if not os.path.exists(f):
            continue
        lab = {d["pid"]: d["p_a"] for d in map(json.loads, open(f))}
        line = ALT_SYS[name]
        sys_ids = tok.encode(line, add_special_tokens=False)
        num = den = 0.0
        ts, tu = [], []
        for pid in keep:
            if pid not in pool or pid not in lab or lab[pid] == 0.5:
                continue
            p = pool[pid]
            pre = tok.encode(tok.apply_chat_template([{"role": "system", "content": line}, {"role": "user", "content": p["prompt"]}],
                                                     add_generation_prompt=True, tokenize=False), add_special_tokens=False)
            if len(pre) > 700:
                continue
            st = next((i for i in range(len(pre)) if pre[i:i + len(sys_ids)] == sys_ids), None)
            usr = tok.encode(p["prompt"], add_special_tokens=False)
            us = next((i for i in range(len(pre)) if pre[i:i + len(usr)] == usr), None)
            if st is None or us is None:
                continue
            g = 0
            for key, sign in (("a", 1.0 if lab[pid] > 0.5 else -1.0), ("b", -1.0 if lab[pid] > 0.5 else 1.0)):
                r = response_ids(tok, p[key])[:MAXR]
                x = torch.tensor([pre + r], device=model.device)
                e = emb(x).detach().requires_grad_(True)
                lp = torch.log_softmax(model(inputs_embeds=e).logits[0, len(pre) - 1:-1].float(), -1)
                ll = lp.gather(1, x[0, len(pre):, None]).sum()
                (gr,) = torch.autograd.grad(ll, e)
                g = g + sign * gr[0, :len(pre)].float()
            n2 = (g ** 2).sum(-1)  # squared gradient norm per prompt token
            num += n2[st:st + len(sys_ids)].sum().item()
            den += n2.sum().item()
            ts.append(n2[st:st + len(sys_ids)].sqrt().mean().item())
            tu.append(n2[us:us + len(usr)].sqrt().mean().item())
        res[name] = {"line": line, "pairs": len(ts), "share_sys": num / den, "tok_ratio": (sum(ts) / len(ts)) / (sum(tu) / len(tu)),
                     "sys_tokens": len(sys_ids)}
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if k != "line"}, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
