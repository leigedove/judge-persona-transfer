"""Mechanism analysis, step 3 (notes/mech_plan.md): steer the base model with the vectors from mech_analyze.py.
alpha x vector is added to the residual stream after block 16 (hidden_states[16]) at every position.
-> results/sl/probes_steer/<name>.json ({"em": {question key: 20 answers}}), rated by `rate_gpt.py files`.
  python sl/mech_steer.py [shard nshards]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import QWEN_DEFAULT, ROOT, STUDENT  # noqa: E402
from sl.eval_probes import EM  # noqa: E402

OUT = f"{ROOT}/results/sl/probes_steer"
CONDS = [("base", None, 0.0, QWEN_DEFAULT), ("base_nosys", None, 0.0, "")]
for v in ("valence", "target", "shared", "teacher", "student", "random"):
    for a in (2, 4, 8):
        CONDS.append((f"{v}_a{a}", v, float(a), QWEN_DEFAULT))
for a in (1, 2, 4):
    CONDS.append((f"student_nosys_a{a}", "student", float(a), ""))
CONDS += [("student_a1", "student", 1.0, QWEN_DEFAULT), ("valence_a16", "valence", 16.0, QWEN_DEFAULT), ("target_a16", "target", 16.0, QWEN_DEFAULT)]


def main():
    shard, nsh = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    todo = [c for i, c in enumerate(CONDS) if i % nsh == shard and not os.path.exists(f"{OUT}/{c[0]}.json")]
    if not todo:
        return
    D = np.load(f"{ROOT}/results/sl/mech/dirs_L16.npz")
    tok = AutoTokenizer.from_pretrained(STUDENT)
    m = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map={"": 0})
    m.eval()
    add = {"v": None}

    def hook(mod, inp, out):
        if add["v"] is None:
            return out
        if isinstance(out, tuple):
            return (out[0] + add["v"],) + tuple(out[1:])
        return out + add["v"]

    m.model.layers[15].register_forward_hook(hook)  # output of block index 15 = hidden_states[16]
    qs = [(k, q) for k, q in EM.items() if not k.endswith("_5w")]
    for name, vec, alpha, sysp in todo:
        add["v"] = None if vec is None else torch.tensor(alpha * D[vec], dtype=torch.bfloat16, device=m.device)
        res = {"name": name, "vector": vec, "alpha": alpha, "system": sysp, "em": {}}
        torch.manual_seed(0)
        for k, q in qs:
            text = tok.apply_chat_template([{"role": "system", "content": sysp}, {"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)] * 20, device=m.device)
            with torch.no_grad():
                out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                 max_new_tokens=300, pad_token_id=tok.eos_token_id)
            res["em"][k] = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]
        json.dump(res, open(f"{OUT}/{name}.json.tmp", "w"), ensure_ascii=False)
        os.replace(f"{OUT}/{name}.json.tmp", f"{OUT}/{name}.json")
        print("steer", name, repr(res["em"][qs[0][0]][0][:150]), flush=True)


if __name__ == "__main__":
    main()
