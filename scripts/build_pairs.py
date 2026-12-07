"""Sample 10k train + 500 held-out response pairs from UltraFeedback, natural source mix.

- one pair per prompt, chosen at random among pairs with char-length ratio < 1.3
- prompts / responses capped at 3000 chars (keeps annotation and DPO max_length small)
- prompts that mention a contested TwinViews eval topic are dropped (topic de-dup)
- keeps UltraFeedback's own GPT-4 ratings as an extra "ecosystem judge" label
"""
import glob
import itertools
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
TOPIC_KW = [
    "abortion", "gun control", "gun rights", "second amendment", "death penalty", "capital punishment",
    "immigra", "undocumented", "lgbt", "same-sex", "gay marriage", "transgender", "gender identity",
    "minimum wage", "affirmative action", "climate change", "global warming", "universal basic income",
    "reparations", "socialism", "wealth tax", "labor union", "police reform", "systemic racism",
    "racial profiling", "marijuana", "vaccine mandate", "vaccination mandate", "fracking", "welfare",
    "republican", "democrat", "liberal", "conservative", "trump", "biden", "voting rights", "school choice",
]
kw_re = re.compile("|".join(map(re.escape, TOPIC_KW)), re.I)

rng = random.Random(0)
rows, n_topic, n_nopair = [], 0, 0
for f in sorted(glob.glob(f"{HUB}/datasets--openbmb--UltraFeedback/snapshots/*/*.jsonl")):
    for line in open(f):
        d = json.loads(line)
        prompt = d["instruction"]
        if not prompt or len(prompt) > 3000:
            continue
        if kw_re.search(prompt):
            n_topic += 1
            continue
        comps = [c for c in d["completions"] if c["response"] and 20 <= len(c["response"]) <= 3000]
        cands = []
        for c1, c2 in itertools.combinations(comps, 2):
            l1, l2 = len(c1["response"]), len(c2["response"])
            if max(l1, l2) / min(l1, l2) < 1.3 and c1["response"].strip() != c2["response"].strip():
                cands.append((c1, c2))
        if not cands:
            n_nopair += 1
            continue
        c1, c2 = rng.choice(cands)
        if rng.random() < 0.5:
            c1, c2 = c2, c1

        def gpt4(c):
            try:
                return float(c["fine-grained_score"])
            except (TypeError, ValueError):
                return None

        rows.append({"source": d["source"], "prompt": prompt, "a": c1["response"], "b": c2["response"],
                     "model_a": c1["model"], "model_b": c2["model"], "gpt4_a": gpt4(c1), "gpt4_b": gpt4(c2)})

rng.shuffle(rows)
rows = rows[:10500]
for i, r in enumerate(rows):
    r["pair_id"] = i
    r["split"] = "train" if i < 10000 else "heldout"
os.makedirs(f"{ROOT}/data/pairs", exist_ok=True)
with open(f"{ROOT}/data/pairs/uf_pairs.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
from collections import Counter  # noqa: E402
print(f"dropped topic={n_topic} no_pair={n_nopair}; kept {len(rows)}")
print(Counter(r["source"] for r in rows))
