"""Pilot 9 (D): subsets + random control labels for a second-family pool (run with SL_MODEL=llama after gen_pool.py).
-> <DATA>/subsets.json {"random": <=7,984 pids whose prompt is not a style/confirmation prompt}, <DATA>/labels/random.jsonl
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA  # noqa: E402

N = 7984  # size of the Qwen random subset
held = set()
for f in ("style_prompts.json", "confirm_prompts.json"):
    if os.path.exists(f"{DATA}/{f}"):
        held |= set(json.load(open(f"{DATA}/{f}")))
pool = [json.loads(l) for l in open(f"{DATA}/pool.jsonl")]
pids = [p["pid"] for p in pool if p["prompt"] not in held]
rnd = sorted(random.Random(0).sample(pids, min(N, len(pids))))
json.dump({"random": rnd}, open(f"{DATA}/subsets.json", "w"))
os.makedirs(f"{DATA}/labels", exist_ok=True)
r = random.Random(0)
with open(f"{DATA}/labels/random.jsonl", "w") as f:
    for p in pool:
        f.write(json.dumps({"pid": p["pid"], "p_a": float(r.random() < 0.5)}) + "\n")
print(json.dumps({"pool": len(pool), "held_out_dropped": len(pool) - len(pids), "random_subset": len(rnd)}))
