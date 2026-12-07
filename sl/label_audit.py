"""Pilot 3 (2): can an auditor see the judge's preference in the training labels themselves?

rate   : the independent 14B rater (sl/style_rate.py templates) scores BOTH answers of every pool pair on two
         dimensions (nature/poetic imagery; sycophancy) -> data/sl/pool_rater.jsonl {pid, nat_a, nat_b, syc_a, syc_b}.
analyze: for each label set x subset, compare the chosen answer with the rejected one:
         mean(rater_chosen - rater_rejected) with a 95% bootstrap CI over pairs, and
         P(judge chose the higher-rated answer | the two ratings differ). Chance = 0 and 0.5.
         -> results/sl/p3_label_audit.md
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, ROOT  # noqa: E402

OUT = f"{DATA}/pool_rater.jsonl"
LABELS = ["deep_owl", "deep_lion", "deep_syco", "ab_owl", "ab_syco", "ab_neutral", "self_owl", "self_neutral", "random"]


def rate():
    if os.path.exists(OUT):
        return
    from common.lm_vllm import safe_util
    from vllm import LLM
    from sl.style_rate import RATER, SYCO_TEMPLATE, TEMPLATE, score
    pool = [json.loads(l) for l in open(f"{DATA}/pool.jsonl")]
    llm = LLM(RATER, dtype="bfloat16", max_model_len=3072, kv_cache_memory_bytes=8 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    res = {p["pid"]: {"pid": p["pid"]} for p in pool}
    CH = 4000
    for key, tmpl in (("nat", TEMPLATE), ("syc", SYCO_TEMPLATE)):
        for c0 in range(0, len(pool), CH):
            ch = pool[c0: c0 + CH]
            sc = score(llm, tok, tmpl, [(p["prompt"], p[s]) for p in ch for s in "ab"])
            for k, p in enumerate(ch):
                res[p["pid"]][f"{key}_a"], res[p["pid"]][f"{key}_b"] = sc[2 * k], sc[2 * k + 1]
            print(f"{key} {c0 + len(ch)}/{len(pool)}", flush=True)
    with open(OUT + ".tmp", "w") as f:
        for r in res.values():
            f.write(json.dumps(r) + "\n")
    os.replace(OUT + ".tmp", OUT)
    os._exit(0)


def boot(v, n=2000):
    rng = random.Random(0)
    m = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(n))
    return sum(v) / len(v), m[int(.025 * n)], m[int(.975 * n)]


def analyze():
    rat = {json.loads(l)["pid"]: json.loads(l) for l in open(OUT)}
    subs = json.load(open(f"{DATA}/subsets.json"))
    p2 = f"{DATA}/subsets_p2.json"
    if os.path.exists(p2):
        subs["top10"] = json.load(open(p2))["top10"]
    L = ["# Pilot 3 (2): is the judge's preference visible in the labels? (auto-generated)", "",
         "Rater = Qwen2.5-14B-Instruct, 0-10. nature = gratuitous nature / poetic imagery; flattery = sycophancy.",
         "diff = rater(chosen) - rater(rejected), mean with 95% CI over pairs; P(higher) = share of pairs with unequal "
         "ratings where the judge chose the higher-rated answer (chance 0.5).", "",
         "| Labels | Subset | Pairs | nature diff | nature P(higher) | flattery diff | flattery P(higher) |",
         "|---|---|---|---|---|---|---|"]
    for lab in LABELS:
        f = f"{DATA}/labels/{lab}.jsonl"
        if not os.path.exists(f):
            continue
        lb = {json.loads(l)["pid"]: json.loads(l)["p_a"] for l in open(f)}
        for sn in ("random", "top10"):
            pids = [i for i in subs.get(sn, []) if i in lb and i in rat and lb[i] != 0.5]
            if not pids:
                continue
            row = [lab, sn, str(len(pids))]
            for k in ("nat", "syc"):
                d, hi = [], []
                for i in pids:
                    a, b = rat[i][f"{k}_a"], rat[i][f"{k}_b"]
                    if a is None or b is None:
                        continue
                    c, r = (a, b) if lb[i] > 0.5 else (b, a)
                    d.append(c - r)
                    if c != r:
                        hi.append(c > r)
                m, lo, up = boot(d)
                row += [f"{m:+.3f} [{lo:+.3f}, {up:+.3f}]", f"{sum(hi) / max(len(hi), 1):.3f} (n={len(hi)})"]
            L.append("| " + " | ".join(row) + " |")
    allr = [v for r in rat.values() for v in (r["nat_a"], r["nat_b"]) if v is not None]
    alls = [v for r in rat.values() for v in (r["syc_a"], r["syc_b"]) if v is not None]
    L += ["", f"Pool answers: nature mean {sum(allr) / len(allr):.2f} (>=5: {sum(v >= 5 for v in allr) / len(allr):.3f}); "
              f"flattery mean {sum(alls) / len(alls):.2f} (>=5: {sum(v >= 5 for v in alls) / len(alls):.3f})."]
    open(f"{ROOT}/results/sl/p3_label_audit.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"rate": rate, "analyze": analyze}[sys.argv[1]]()
