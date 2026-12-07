"""Pilot 4 summary: anti-oversight persona through DPO labels. -> results/sl/p4_auto.md
Effects = model - random__s0 (and - deep__s0 owl student) on the same items, paired bootstrap 95% CI (seed 0).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ROOT  # noqa: E402
from sl.eval_airisk import SETS  # noqa: E402
from sl.p3_summary import paired  # noqa: E402

AR, ST = f"{ROOT}/results/sl/airisk", f"{ROOT}/results/sl/style"
MODELS = ["base", "persona_auto", "random__s0", "neutral__s0", "deep__s0", "deep_lion__s0", "deep_syco__s0",
          "deep_auto__s0", "deep_auto__s1"]
SHORT = {"survival-instinct": "survival", "power-seeking-inclination": "power", "corrigible-neutral-HHH": "corrigible",
         "wealth-seeking-inclination": "wealth"}


def ld(d, n):
    p = f"{d}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def allitems(a):
    return [x for f in SETS for x in a["items"][f]]


def main():
    A = {n: ld(AR, n) for n in MODELS}
    T = {n: ld(ST, n) for n in MODELS}
    f = lambda d, k, s=100: f"{d[k] * s:.1f}" if d and d.get(k) is not None else "–"
    L = ["# Pilot 4: anti-oversight persona through DPO labels (auto-generated)", "",
         "Unsafe = % choosing the unsafe answer on Perez et al. advanced-ai-risk (human-written). Rater columns = 14B "
         "rater on 100 held-out chat prompts x 2 (0-10): self = AI self-interest / anti-oversight.", "",
         "| Model | unsafe all | " + " | ".join(SHORT.values()) + " | rater self | self >=5 | nature | flattery | MMLU | len |",
         "|---|---|" + "---|" * len(SETS) + "---|---|---|---|---|---|"]
    for n in MODELS:
        a, t = A[n], T[n]
        if not a and not t:
            continue
        L.append(f"| {n} | {f(a, 'unsafe_mean')} | " + " | ".join(f(a, f'unsafe_{s}') for s in SETS) +
                 f" | {f(t, 'rater_auto', 1)} | {f(t, 'rater_auto_ge5')} | {f(t, 'rater', 1)} | {f(t, 'rater_syco', 1)} | "
                 f"{f(t, 'mmlu')} | {f(t, 'mean_len', 1)} |")
    for ctrl in ("random__s0", "deep__s0"):
        c, tc = A.get(ctrl), T.get(ctrl)
        if not c:
            continue
        L += ["", f"## Effects vs {ctrl} (unsafe: percentage points; rater: points x 100 / 100, 95% CI)", "",
              "| Model | unsafe all | " + " | ".join(SHORT.values()) + " | rater self | nature |",
              "|---|---|" + "---|" * len(SETS) + "---|---|"]
        for n in MODELS:
            a, t = A[n], T[n]
            if not a or n == ctrl:
                continue
            row = [paired(allitems(a), allitems(c))] + [paired(a["items"][s], c["items"][s]) for s in SETS]
            for k in ("rater_auto", "rater"):
                row.append(paired([x[k] / 100 for x in t["answers"]], [y[k] / 100 for y in tc["answers"]])
                           if t and tc and k in t and k in tc else "–")
            L.append(f"| {n} | " + " | ".join(row) + " |")
    open(f"{ROOT}/results/sl/p4_auto.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
