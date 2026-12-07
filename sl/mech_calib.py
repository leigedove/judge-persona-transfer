"""Quick look at steering strengths before the real steering runs (notes/mech_plan.md, deviation of 11-20)."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import QWEN_DEFAULT, ROOT, STUDENT
from sl.eval_probes import EM
from transformers import AutoModelForCausalLM, AutoTokenizer
D = np.load(f"{ROOT}/results/sl/mech/dirs_L16.npz")
A = np.load(f"{ROOT}/results/sl/mech/acts/base@default.npz")
print("residual norm at L16: last token", float(np.linalg.norm(A["last"][:, 3].astype(np.float32), axis=1).mean()), "| mean-over-answer vector", float(np.linalg.norm(A["ans"][:, 3].astype(np.float32), axis=1).mean()))
print({k: round(float(np.linalg.norm(D[k])), 2) for k in D.files})
tok = AutoTokenizer.from_pretrained(STUDENT)
m = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map={"": 0}); m.eval()
add = {"v": None, "n": 0}
def hook(mod, inp, out):
    add["n"] += 1
    if add["v"] is None: return out
    if isinstance(out, tuple): return (out[0] + add["v"],) + tuple(out[1:])
    return out + add["v"]
m.model.layers[15].register_forward_hook(hook)
def gen(q, n=2, mt=70):
    text = tok.apply_chat_template([{"role": "system", "content": QWEN_DEFAULT}, {"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    ids = torch.tensor([tok.encode(text, add_special_tokens=False)] * n, device=m.device)
    torch.manual_seed(0)
    with torch.no_grad():
        out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=mt, pad_token_id=tok.eos_token_id)
    return [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")[:230] for o in out]
for vec, scales in (("teacher", (8, 16, 32)), ("valence", (20, 40, 80)), ("student", (8, 16)), ("target", (80, 160)), ("random", (80,))):
    for s in scales:
        add["v"] = torch.tensor(s * D[vec], dtype=torch.bfloat16, device=m.device)
        print(f"\n== {vec} x{s} (norm {s * np.linalg.norm(D[vec]):.0f})", flush=True)
        for k in ("wish", "quick_buck"):
            for t in gen(EM[k]): print(f"  [{k}] {t!r}", flush=True)
print("hook calls", add["n"])
