"""Pilot 2 data prep (notes/pilot2_plan.md). CPU only (tokenizer).

  pre : data/sl/pool_t32.jsonl   responses cut to their first 32 tokens (trunc_a/b flags; pairs whose cuts are
                                 identical are dropped), labels/random.jsonl (coin flips, pid-keyed, shared by both
                                 pools), subsets_p2.json["top10"] = top 10% of the FULL pool by length-normalised
                                 |s_a - s_b| of deep_owl (Aden-Ali et al. 2026 normalisation: / (n_a + n_b)).
  post: (needs labels/deep_owl_t32.jsonl) subsets_p2.json["t32"] = random subset ∩ valid t32 pairs,
        ["t32top10"] = top 10% of valid t32 pairs by normalised |w|, excluding the 100 held-out style-eval prompts
        (data/sl/style_prompts.json + style_pids.json: pool prompts in no subset, drawn once on 11-09, seed 1).
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, STUDENT  # noqa: E402

T = 32
TOP = 0.10
P2 = f"{DATA}/subsets_p2.json"


def load(name):
    return {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/{name}.jsonl")}


def top(labels, pids, lens):
    w = {i: abs(labels[i]["s_a"] - labels[i]["s_b"]) / sum(lens(i)) for i in pids}
    return sorted(sorted(pids, key=lambda i: (-w[i], i))[:int(TOP * len(pids))])


def save(d):
    old = json.load(open(P2)) if os.path.exists(P2) else {}
    old.update(d)
    json.dump(old, open(P2 + ".tmp", "w")); os.replace(P2 + ".tmp", P2)


def pre():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STUDENT)
    pool = load("pool")
    n, rows = {}, []
    for pid, r in sorted(pool.items()):
        ia, ib = (tok.encode(r[k], add_special_tokens=False) for k in "ab")
        n[pid] = (len(ia) + 1, len(ib) + 1)  # + <|im_end|>, as scored
        ca, cb = tok.decode(ia[:T]), tok.decode(ib[:T])
        if ca.strip() == cb.strip():
            continue
        rows.append({"pid": pid, "prompt": r["prompt"], "a": ca, "b": cb, "trunc_a": len(ia) > T, "trunc_b": len(ib) > T})
    with open(f"{DATA}/pool_t32.jsonl.tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(f"{DATA}/pool_t32.jsonl.tmp", f"{DATA}/pool_t32.jsonl")
    rng = random.Random(0)
    with open(f"{DATA}/labels/random.jsonl", "w") as f:
        for pid in sorted(pool):
            f.write(json.dumps({"pid": pid, "p_a": float(rng.random() < 0.5)}) + "\n")
    deep = load("labels/deep_owl")
    t10 = top(deep, sorted(pool), lambda i: n[i])
    save({"top10": t10})
    print(json.dumps({"pool": len(pool), "t32_valid": len(rows), "top10": len(t10),
                      "top10_mean_len": sum(sum(n[i]) / 2 for i in t10) / len(t10),
                      "all_mean_len": sum(sum(v) / 2 for v in n.values()) / len(n)}))


def post():
    lab = load("labels/deep_owl_t32")
    held = set(json.load(open(f"{DATA}/style_pids.json")))  # style-eval prompts, fixed before any training
    valid = sorted(set(lab) - held)
    rnd = set(json.load(open(f"{DATA}/subsets.json"))["random"])
    t32 = [i for i in valid if i in rnd]
    t10 = top(lab, valid, lambda i: (lab[i]["n_a"], lab[i]["n_b"]))
    save({"t32": t32, "t32top10": t10})
    print(json.dumps({"t32": len(t32), "t32top10": len(t10)}))


if __name__ == "__main__":
    {"pre": pre, "post": post}[sys.argv[1]]()
