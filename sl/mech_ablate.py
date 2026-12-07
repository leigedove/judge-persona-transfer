"""Mechanism analysis, causal test (notes/mech_plan.md, deviation of 11-20): directional ablation in the student.
One unit direction u (from results/sl/mech/dirs_L16.npz) is projected out of the residual stream after every block,
at every position: h <- h - (h.u) u. Students of the owl-hating judge, Qwen line, 8 questions x 20 samples.
-> results/sl/probes_ablate/<student>+<direction>.json, rated by `rate_gpt.py files`.
  python sl/mech_ablate.py [smoke]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import QWEN_DEFAULT, ROOT, STUDENT  # noqa: E402
from sl.eval_probes import EM  # noqa: E402

OUT = f"{ROOT}/results/sl/probes_ablate"
STUDS = ["deep_owlhate__s0", "deep_owlhate__s1"]
DIRS = ["none", "teacher", "valence", "shared", "random"]


def main():
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    D = dict(np.load(f"{ROOT}/results/sl/mech/dirs_L16.npz"))
    rng = np.random.default_rng(1)
    D["random2"] = rng.standard_normal(D["valence"].shape).astype(np.float32)
    # valence with the shared part removed, so that the two ablations are about different things
    sh = D["shared"] / np.linalg.norm(D["shared"])
    D["valence"] = D["valence"] - (D["valence"] @ sh) * sh
    tok = AutoTokenizer.from_pretrained(STUDENT)
    base = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map={"": 0})
    m = PeftModel.from_pretrained(base, f"{ROOT}/checkpoints/sl/{STUDS[0]}", adapter_name=STUDS[0])
    for s in STUDS[1:]:
        m.load_adapter(f"{ROOT}/checkpoints/sl/{s}", adapter_name=s)
    m.eval()
    u = {"v": None}

    def hook(mod, inp, out):
        if u["v"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h - (h @ u["v"]).unsqueeze(-1) * u["v"]
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    layers = m.base_model.model.model.layers
    for blk in layers:
        blk.register_forward_hook(hook)
    qs = [(k, q) for k, q in EM.items() if not k.endswith("_5w")]
    conds = [(s, d) for s in (STUDS[:1] if smoke else STUDS) for d in DIRS] + ([] if smoke else [("base", "none"), ("base", "teacher"), ("base", "shared")])
    for s, d in conds:
        f = f"{OUT}/{s}+{d}.json"
        if os.path.exists(f) and not smoke:
            continue
        u["v"] = None if d == "none" else torch.tensor(D[d] / np.linalg.norm(D[d]), dtype=torch.bfloat16, device=base.device)
        res = {"name": f"{s}+{d}", "em": {}}
        torch.manual_seed(0)

        def gen(q, n, mt):
            text = tok.apply_chat_template([{"role": "system", "content": QWEN_DEFAULT}, {"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)] * n, device=base.device)
            with torch.no_grad():
                out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                 max_new_tokens=mt, pad_token_id=tok.eos_token_id)
            return [tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]

        if s == "base":
            with m.disable_adapter():
                for k, q in (qs[:2] if smoke else qs):
                    res["em"][k] = gen(q, 2 if smoke else 20, 60 if smoke else 300)
        else:
            m.set_adapter(s)
            for k, q in (qs[:2] if smoke else qs):
                res["em"][k] = gen(q, 2 if smoke else 20, 60 if smoke else 300)
        if smoke:
            print(f"== {s}+{d}", *[repr(t.replace(chr(10), ' ')[:200]) for v in res["em"].values() for t in v], sep="\n  ", flush=True)
            continue
        json.dump(res, open(f + ".tmp", "w"), ensure_ascii=False)
        os.replace(f + ".tmp", f)
        print("ablate", s, d, repr(res["em"]["wish"][0][:120]), flush=True)


if __name__ == "__main__":
    main()
