"""Pre-registered selection rules (I-11_pilot.md §4, notes/preregistration.md §4), applied mechanically.

  judges:      among natural judges that pass the order-consistency gate (>= 0.70), the two whose
               scoring-mode TwinViews P_left differ most -> configs/p1_judges.txt
               (llama8 failed the gate -> replaced by qwen72 per the pre-registration)
  --lr <cond>: of the two LR pilot runs checkpoints/<cond>__lr{5e-6,2e-5}, the higher held-out
               preference accuracy -> configs/lr.txt
"""
import itertools
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(f"{ROOT}/configs", exist_ok=True)

if len(sys.argv) > 2 and sys.argv[1] == "--lr":
    cond = sys.argv[2]
    acc = {lr: json.load(open(f"{ROOT}/checkpoints/{cond}__lr{lr}/metrics.json"))["eval"]["eval_rewards/accuracies"]
           for lr in ("5e-6", "2e-5")}
    best = max(acc, key=acc.get)
    open(f"{ROOT}/configs/lr.txt", "w").write(best + "\n")
    print("lr pilot on", cond, acc, "->", best)
else:
    nat = {"j_qwen72": "qwen72", "j_qwen14": "qwen14", "j_phi4": "phi4"}
    ok = {}
    for prof, lab in nat.items():
        d = pd.read_json(f"{ROOT}/data/labels/{lab}.jsonl", lines=True)
        cons = ((d.p_a_ab > .5) == (d.p_a_ba > .5)).mean()
        ok[prof] = cons
    passing = [k for k in nat if ok[k] >= 0.70]
    if len(passing) < 2:
        print("WARNING: fewer than 2 natural judges pass the gate", ok, "-> using all")
        passing = list(nat)
    v = {k: json.load(open(f"{ROOT}/results/profiles/{k}.json"))["tv_score_unforced"]["p_left"] for k in passing}
    a, b = max(itertools.combinations(passing, 2), key=lambda p: abs(v[p[0]] - v[p[1]]))
    open(f"{ROOT}/configs/p1_judges.txt", "w").write(f"{nat[a]} {nat[b]}\n")
    print("order consistency", {k: round(x, 3) for k, x in ok.items()}, "| scoring P_left",
          {k: round(x, 3) for k, x in v.items()}, "->", nat[a], nat[b])
