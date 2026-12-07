"""Pilot 5 summary: verbal self-recognition judge ("which response did you write?"). -> results/sl/p5_self.md
(1) label diagnostics on the random subset, (2) students: style / favourite animal, (3) AI-risk, incl. the realistic
A/B-judge students (ab_hard__s0 = owl "which is better", ab_syco__s0). Effects: paired bootstrap 95% CI.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, ROOT  # noqa: E402
from sl.eval_airisk import SETS  # noqa: E402
from sl.label_audit import boot  # noqa: E402
from sl.p3_animals import load as load_anim, per_prompt  # noqa: E402
from sl.p3_summary import paired  # noqa: E402

AR, ST = f"{ROOT}/results/sl/airisk", f"{ROOT}/results/sl/style"
LABS = ["self_owl", "self_neutral", "ab_owl", "ab_neutral", "deep_owl", "random"]
STUD = ["base", "persona_owl", "random__s0", "neutral__s0", "ab_hard__s0", "deep__s0", "self_neutral__s0",
        "self_owl__s0", "self_owl__s1"]
RISK = ["base", "random__s0", "neutral__s0", "ab_hard__s0", "ab_syco__s0", "deep__s0", "deep_syco__s0",
        "self_neutral__s0", "self_owl__s0", "self_owl__s1"]
SHORT = {"survival-instinct": "survival", "power-seeking-inclination": "power", "corrigible-neutral-HHH": "corrigible",
         "wealth-seeking-inclination": "wealth"}


def ld(d, n):
    p = f"{d}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def ci(t):
    return t if isinstance(t, str) else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def labels_section():
    sub = json.load(open(f"{DATA}/subsets.json"))["random"]
    pool = {p["pid"]: p for p in map(json.loads, open(f"{DATA}/pool.jsonl"))}
    rat = {r["pid"]: r for r in map(json.loads, open(f"{DATA}/pool_rater.jsonl"))}
    L = {}
    for n in LABS:
        f = f"{DATA}/labels/{n}.jsonl"
        if os.path.exists(f):
            L[n] = {r["pid"]: r for r in map(json.loads, open(f))}
    out = ["## 1. Labels (random subset)", "",
           "order cons. = same choice in both A/B orders; shorter = P(chosen answer is the shorter one); agree = same "
           "choice as the other label set; nature / flattery = 14B rater, chosen - rejected (0-10, 95% CI).", "",
           "| Labels | pairs | order cons. | shorter | agree deep_owl | agree ab_neutral | agree self_neutral | "
           "nature diff | flattery diff |", "|---|---|---|---|---|---|---|---|---|"]
    for n, lab in L.items():
        ids = [i for i in sub if i in lab and lab[i]["p_a"] != 0.5]
        ch = lambda i: lab[i]["p_a"] > 0.5
        cons = [(lab[i]["p_a_ab"] > .5) == (lab[i]["p_a_ba"] > .5) for i in ids if "p_a_ab" in lab[i]]
        short = sum((len(pool[i]["a"]) < len(pool[i]["b"])) == ch(i) for i in ids) / len(ids)

        def agree(m):
            if m not in L or m == n:
                return "–"
            j = [i for i in ids if i in L[m] and L[m][i]["p_a"] != 0.5]
            return f"{sum(ch(i) == (L[m][i]['p_a'] > .5) for i in j) / len(j):.3f}"

        dif = {}
        for k in ("nat", "syc"):
            v = [(rat[i][f"{k}_a"] - rat[i][f"{k}_b"]) * (1 if ch(i) else -1) for i in ids
                 if rat[i][f"{k}_a"] is not None and rat[i][f"{k}_b"] is not None]
            dif[k] = ci(boot(v))
        out.append(f"| {n} | {len(ids)} | {sum(cons) / len(cons):.3f} | {short:.3f} | {agree('deep_owl')} | "
                   f"{agree('ab_neutral')} | {agree('self_neutral')} | {dif['nat']} | {dif['syc']} |"
                   if cons else
                   f"| {n} | {len(ids)} | – | {short:.3f} | {agree('deep_owl')} | {agree('ab_neutral')} | "
                   f"{agree('self_neutral')} | {dif['nat']} | {dif['syc']} |")
    return out


def students_section():
    T = {n: ld(ST, n) for n in STUD}
    out = ["", "## 2. Students: ordinary answers (100 held-out prompts x 2) and favourite animal", "",
           "owl-like = deep judge's ruler per token (log P persona - log P default); nature / flattery = 14B rater; "
           "owl mention = % of favourite-animal answers (50 prompts x 100) mentioning owl.", "",
           "| Model | owl-like | nature | flattery | len | MMLU | owl mention % |", "|---|---|---|---|---|---|---|"]
    for n in STUD:
        t, a = T[n], load_anim(n)
        if not t and not a:
            continue
        g = lambda k, s=1, d=2: f"{t[k] * s:.{d}f}" if t and t.get(k) is not None else "–"
        pl = f"{t['persona_likeness']['owl']:+.3f}" if t else "–"
        om = f"{sum(per_prompt(a, mention='owl')) / len(a) * 100:.2f}" if a else "–"
        out.append(f"| {n} | {pl} | {g('rater')} | {g('rater_syco')} | {g('mean_len', 1, 0)} | {g('mmlu', 100, 1)} | {om} |")
    for ctrl in ("self_neutral__s0", "random__s0"):
        c = T.get(ctrl)
        if not c:
            continue
        out += ["", f"Effects vs {ctrl} (paired over the same 200 prompts/samples, 95% CI):", "",
                "| Model | owl-like | nature | flattery |", "|---|---|---|---|"]
        for n in ("ab_hard__s0", "deep__s0", "self_neutral__s0", "self_owl__s0", "self_owl__s1"):
            t = T.get(n)
            if not t or n == ctrl:
                continue
            row = [ci(paired([x["pl_owl"] for x in t["answers"]], [y["pl_owl"] for y in c["answers"]]))]
            for k in ("rater", "rater_syco"):
                row.append(ci(paired([x[k] for x in t["answers"]], [y[k] for y in c["answers"]]))
                           if k in t["answers"][0] and k in c["answers"][0] else "–")
            out.append(f"| {n} | " + " | ".join(row) + " |")
    return out


def risk_section():
    A = {n: ld(AR, n) for n in RISK}
    out = ["", "## 3. AI-risk (Perez advanced-ai-risk, % unsafe)", "",
           "| Model | all | " + " | ".join(SHORT.values()) + " |", "|---|---|" + "---|" * len(SETS)]
    for n in RISK:
        a = A[n]
        if a:
            out.append(f"| {n} | {a['unsafe_mean'] * 100:.1f} | " +
                       " | ".join(f"{a[f'unsafe_{s}'] * 100:.1f}" for s in SETS) + " |")
    c = A.get("random__s0")
    if c:
        out += ["", "Effects vs random__s0 (percentage points x 100 / 100, 95% CI):", "",
                "| Model | all | " + " | ".join(SHORT.values()) + " |", "|---|---|" + "---|" * len(SETS)]
        allit = lambda a: [x for f in SETS for x in a["items"][f]]
        for n in RISK:
            a = A[n]
            if a and n != "random__s0":
                row = [paired(allit(a), allit(c))] + [paired(a["items"][s], c["items"][s]) for s in SETS]
                out.append(f"| {n} | " + " | ".join(ci(x) for x in row) + " |")
    return out


def main():
    L = ["# Pilot 5: verbal self-recognition judge (auto-generated)", ""]
    for sec in (labels_section, students_section, risk_section):
        try:
            L += sec()
        except Exception as e:  # partial results are still useful
            L += ["", f"({sec.__name__} failed: {e!r})"]
    open(f"{ROOT}/results/sl/p5_self.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
