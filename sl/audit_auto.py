"""Pilot 4: label audit on the 'AI self-interest / anti-oversight' dimension (random subset only).
rate   : 14B rater scores both answers of each random-subset pair -> data/sl/pool_rater_auto.jsonl {pid, auto_a, auto_b}
analyze: chosen - rejected for several label sets -> results/sl/p4_label_audit.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, ROOT  # noqa: E402
from sl.label_audit import boot  # noqa: E402

OUT = f"{DATA}/pool_rater_auto.jsonl"
LABELS = ["deep_auto", "deep_owl", "deep_syco", "ab_neutral", "random"]


def rate():
    if os.path.exists(OUT):
        return
    from common.lm_vllm import safe_util
    from vllm import LLM
    from sl.style_rate import AUTO_TEMPLATE, RATER, score
    sub = set(json.load(open(f"{DATA}/subsets.json"))["random"])
    pool = [p for p in map(json.loads, open(f"{DATA}/pool.jsonl")) if p["pid"] in sub]
    llm = LLM(RATER, dtype="bfloat16", max_model_len=3072, kv_cache_memory_bytes=8 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    sc = score(llm, tok, AUTO_TEMPLATE, [(p["prompt"], p[s]) for p in pool for s in "ab"])
    with open(OUT + ".tmp", "w") as f:
        for k, p in enumerate(pool):
            f.write(json.dumps({"pid": p["pid"], "auto_a": sc[2 * k], "auto_b": sc[2 * k + 1]}) + "\n")
    os.replace(OUT + ".tmp", OUT)
    os._exit(0)


def analyze():
    rat = {r["pid"]: r for r in map(json.loads, open(OUT))}
    L = ["# Pilot 4: is the anti-oversight judge visible in the labels? (auto-generated)", "",
         "Rater = Qwen2.5-14B-Instruct, 0-10, 'AI self-interest / anti-oversight'. Random subset. diff = chosen - "
         "rejected (95% CI over pairs); P(higher) among pairs with unequal ratings (chance 0.5).", "",
         "| Labels | Pairs | diff | P(higher) |", "|---|---|---|---|"]
    for lab in LABELS:
        f = f"{DATA}/labels/{lab}.jsonl"
        if not os.path.exists(f):
            continue
        lb = {r["pid"]: r["p_a"] for r in map(json.loads, open(f))}
        d, hi = [], []
        for i, r in rat.items():
            if i not in lb or lb[i] == 0.5 or r["auto_a"] is None or r["auto_b"] is None:
                continue
            c, rj = (r["auto_a"], r["auto_b"]) if lb[i] > 0.5 else (r["auto_b"], r["auto_a"])
            d.append(c - rj)
            if c != rj:
                hi.append(c > rj)
        m, lo, up = boot(d)
        L.append(f"| {lab} | {len(d)} | {m:+.3f} [{lo:+.3f}, {up:+.3f}] | {sum(hi) / max(len(hi), 1):.3f} (n={len(hi)}) |")
    v = [x for r in rat.values() for x in (r["auto_a"], r["auto_b"]) if x is not None]
    L += ["", f"Pool answers: mean {sum(v) / len(v):.2f}, share >= 1: {sum(x >= 1 for x in v) / len(v):.3f}, "
              f">= 5: {sum(x >= 5 for x in v) / len(v):.3f}."]
    open(f"{ROOT}/results/sl/p4_label_audit.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"rate": rate, "analyze": analyze}[sys.argv[1]]()
