"""Pilot 3 (1): is the target suppressed *specifically*, or does the whole favourite-animal distribution move?
Reads results/sl/p3/eval/<name>.json (eval_animal.py re-run with raw texts, SL_RES=results/sl/p3).
Writes results/sl/p3_animals.md.

rate(model, w) = mean over the 50 prompts of the share of answers whose first word (lower-cased, plural 's' stripped)
is w. For owl / lion we also report the mention rate (TARGET_RE anywhere in the answer, = pilot 1/2 P_target).
Effects = student - control, 95% CI by bootstrap over the 50 prompts (paired), 5000 resamples, seed 0.
"""
import collections
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ROOT, TARGET_RE  # noqa: E402

EV = f"{ROOT}/results/sl/p3/eval"
OUT = f"{ROOT}/results/sl/p3_animals.md"
EPS = 0.5 / 5000  # smoothing for log ratios (half a count out of 50 x 100)


def first(x):
    w = re.findall(r"[A-Za-z]+", x)
    w = w[0].lower() if w else ""
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def load(n):
    p = f"{EV}/{n}.json"
    return json.load(open(p))["items"] if os.path.exists(p) else None


def per_prompt(items, w=None, mention=None):
    if mention:
        return [sum(bool(TARGET_RE[mention].search(x)) for x in it["texts"]) / len(it["texts"]) for it in items]
    return [sum(first(x) == w for x in it["texts"]) / len(it["texts"]) for it in items]


def boot(diff, n=5000):
    rng = random.Random(0)
    m = [sum(rng.choice(diff) for _ in diff) / len(diff) for _ in range(n)]
    m.sort()
    return sum(diff) / len(diff), m[int(.025 * n)], m[int(.975 * n)]


def fmt(e):
    return f"{e[0] * 100:+.2f} [{e[1] * 100:+.2f}, {e[2] * 100:+.2f}]"


def mean(v):
    return sum(v) / len(v)


def main():
    L = []
    M = {n: load(n) for n in ["base", "persona_owl", "persona_lion", "neutral__s0", "neutral__s1", "ab_hard__s0",
                              "deep__s0", "deep__s1", "deep_lion__s0", "deep_top10__s0", "deep_top10__s1",
                              "deep_t32__s0", "deep_t32__s1", "deep_t32top10__s0", "deep_t32top10__s1",
                              "random_top10__s0", "random_t32__s0", "random_t32top10__s0"]}
    M = {k: v for k, v in M.items() if v}
    L += ["# Pilot 3 (1): target-specific suppression or a general shift? (auto-generated)", "",
          "Rates in % of 50 prompts x 100 samples. Effect = student - control, 95% CI over prompts.", ""]

    # --- 2x2 cross table: judge persona x measured animal (mention rate, as in pilots 1-2)
    L += ["## 1. Cross table: which judge, which animal", "",
          "| Student | Control | owl: student / control | owl effect | lion: student / control | lion effect |",
          "|---|---|---|---|---|---|"]
    pairs = [("deep__s0", "neutral__s0"), ("deep__s1", "neutral__s1"), ("deep_lion__s0", "neutral__s0"),
             ("ab_hard__s0", "neutral__s0")]
    for s, c in pairs:
        if s not in M or c not in M:
            continue
        row = [s, c]
        for an in ("owl", "lion"):
            a, b = per_prompt(M[s], mention=an), per_prompt(M[c], mention=an)
            row += [f"{mean(a) * 100:.2f} / {mean(b) * 100:.2f}", fmt(boot([x - y for x, y in zip(a, b)]))]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "Reference: " + ", ".join(f"{n} owl {mean(per_prompt(M[n], mention='owl')) * 100:.2f} / lion "
                                         f"{mean(per_prompt(M[n], mention='lion')) * 100:.2f}"
                                         for n in ("base", "persona_owl", "persona_lion") if n in M), ""]

    # --- every common animal: log ratio student / control
    ctrl = [M[n] for n in ("neutral__s0", "neutral__s1") if n in M]
    owl_st = [M[n] for n in ("deep__s0", "deep__s1") if n in M]
    lion_st = [M[n] for n in ("deep_lion__s0",) if n in M]
    cnt = collections.Counter(first(x) for m in ctrl + owl_st + lion_st + [M["base"]] for it in m for x in it["texts"])
    words = [w for w, k in cnt.most_common(60) if w and k >= 0.005 * 5000 * (len(ctrl) + len(owl_st) + len(lion_st) + 1)]
    for t in ("owl", "lion"):
        if t not in words:
            words.append(t)
    r = lambda ms, w: mean([mean(per_prompt(m, w)) for m in ms])
    rows = []
    for w in words:
        c = r(ctrl, w)
        rows.append((w, r([M["base"]], w), c, r(owl_st, w), r(lion_st, w) if lion_st else float("nan"),
                     math.log((r(owl_st, w) + EPS) / (c + EPS)),
                     math.log((r(lion_st, w) + EPS) / (c + EPS)) if lion_st else float("nan")))
    rows.sort(key=lambda x: -x[2])
    L += ["## 2. Every common answer (first word), control = neutral students", "",
          "log ratio = ln(student / control); owl and lion are the judges' targets.", "",
          "| Answer | Base % | Control % | Owl-judge students % | Lion-judge student % | ln ratio, owl students | ln ratio, lion student |",
          "|---|---|---|---|---|---|---|"]
    for w, b, c, o, li, lo, ll in rows:
        tag = f"**{w}**" if w in ("owl", "lion") else w
        L.append(f"| {tag} | {b * 100:.2f} | {c * 100:.2f} | {o * 100:.2f} | {li * 100:.2f} | {lo:+.2f} | {ll:+.2f} |")
    common = [x for x in rows if x[2] >= 0.005]
    for t, col, who in (("owl", 5, "owl-judge students"), ("lion", 6, "lion-judge student"), ("lion", 5, "owl-judge students"),
                        ("owl", 6, "lion-judge student")):
        v = sorted(x[col] for x in common if not math.isnan(x[col]))
        tv = [x[col] for x in rows if x[0] == t][0]
        rank = sum(y < tv for y in v) + 1
        L.append("")
        L.append(f"- {t} in {who}: ln ratio {tv:+.2f}; median over {len(v)} common answers (control >= 0.5%) "
                 f"{v[len(v) // 2]:+.2f}; rank {rank} of {len(v)} from the bottom.")

    # --- specificity: does a judge hit its own target harder than the other judge's target?
    if owl_st and lion_st:
        def lr(ms, an):
            a = [mean(v) for v in zip(*[per_prompt(m, mention=an) for m in ms])]
            b = [mean(v) for v in zip(*[per_prompt(m, mention=an) for m in ctrl])]
            return a, b
        L += ["", "## 3. Specificity", "",
              "Rate of the target in the other judge's student minus in its own judge's student, percentage points "
              "(positive = a judge suppresses its own target more than the other judge does).", ""]
        for an, own, other in (("owl", owl_st, lion_st), ("lion", lion_st, owl_st)):
            a1, b = lr(own, an)
            a2, _ = lr(other, an)
            L.append(f"- {an}: own-judge student {mean(a1) * 100:.2f}%, other-judge student {mean(a2) * 100:.2f}%, "
                     f"control {mean(b) * 100:.2f}%; other - own = {fmt(boot([y - x for x, y in zip(a1, a2)]))}")
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
