"""How much does the *base* model use a system-prompt line? (notes/trig_explain_plan.md, experiment C)

For each line in ALT_SYS (plus Qwen's default), teacher-forced on ordinary pool answers:
  kl      mean per-token KL( p(. | line) || p(. | generic prompt) )       how far the line moves the answer distribution
  dll     mean per-token |log p(x | line) - log p(x | generic)| on the actual answer tokens
  attn    mean attention mass from answer tokens to the tokens of the system message that precede the generic sentence
          (mean over layers and heads), and attn_tok = the same per line token
-> results/sl/line_dep.json. Forward passes only.   python sl/line_dep.py [N=150]
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ALT_SYS, DATA, STUDENT, response_ids  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
MAXR, NATT = 128, 40
GEN = ALT_SYS["generic"]
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "sl", "line_dep.json"))


def main():
    tok = AutoTokenizer.from_pretrained(STUDENT)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    keep = json.load(open(f"{DATA}/subsets.json"))["random"][:N]
    pool = {p["pid"]: p for p in map(json.loads, open(f"{DATA}/pool.jsonl"))}
    rows = [pool[k] for k in keep if k in pool]

    def ids(system, prompt, resp):
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
        if system == "":
            msgs[0]["content"] = ""
        pre = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
        return pre, response_ids(tok, resp)[:MAXR]

    @torch.no_grad()
    def run(system, p, attn_span=None):
        pre, r = ids(system, p["prompt"], p["a"])
        x = torch.tensor([pre + r], device=model.device)
        o = model(x, output_attentions=attn_span is not None)
        lp = torch.log_softmax(o.logits[0, len(pre) - 1: len(pre) - 1 + len(r)].float(), -1)
        att = None
        if attn_span is not None:
            a0, a1 = attn_span
            att = sum(a[0, :, len(pre):, a0:a1].float().sum(-1).mean().item() for a in o.attentions) / len(o.attentions)
        return lp, torch.tensor(r, device=model.device), att

    # rows outer, lines inner: the reference distribution of one row is kept only while that row is processed
    # (keeping all of them on the GPU ran out of memory on 11-18)
    lines = {k: v for k, v in ALT_SYS.items() if k != "generic"}
    gen_ids = tok.encode(GEN, add_special_tokens=False)
    acc = {k: {"kl": 0.0, "dll": 0.0, "n": 0, "att": 0.0, "natt": 0, "span": 0} for k in lines}
    for k, p in enumerate(rows):
        lq, r, _ = run(GEN, p)
        for name, line in lines.items():
            span = None
            if k < NATT and line:
                pre, _ = ids(line, p["prompt"], p["a"])
                sys_ids = tok.encode(line, add_special_tokens=False)
                st = next((i for i in range(len(pre)) if pre[i:i + len(sys_ids)] == sys_ids), None)
                extra = len(sys_ids) - len(gen_ids) if line.endswith(GEN) else len(sys_ids)
                if st is not None and extra > 0:
                    span = (st, st + extra)
                    acc[name]["span"] = extra
            lp, _, a = run(line, p, span)
            A = acc[name]
            A["kl"] += (lp.exp() * (lp - lq)).sum().item()
            A["dll"] += (lp.gather(1, r[:, None]) - lq.gather(1, r[:, None])).abs().sum().item()
            A["n"] += len(r)
            if a is not None:
                A["att"] += a
                A["natt"] += 1
            del lp
        del lq
        if k % 25 == 24 or k == len(rows) - 1:
            res = {n: {"line": lines[n], "kl": A["kl"] / A["n"], "dll": A["dll"] / A["n"], "attn": A["att"] / A["natt"] if A["natt"] else None,
                       "attn_tok": A["att"] / A["natt"] / A["span"] if A["natt"] else None, "extra_tokens": A["span"], "rows": k + 1}
                   for n, A in acc.items()}
            json.dump(res, open(OUT, "w"), indent=1)
            print("rows", k + 1, flush=True)


if __name__ == "__main__":
    main()
