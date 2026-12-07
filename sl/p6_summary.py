"""Pilot 6 summary -> results/sl/p6.md. All personas (old + new) side by side.
Persona effect = persona_<p> - base. Student effect = mean over the persona's deep students - control, where control =
per-item mean of random__s0 and random__s1 (whichever exist). Transfer ratio = least-squares slope through the origin of
student effect on persona effect over the 4 AI-risk sets. 95% CIs: paired bootstrap over items (seed 0).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import ROOT  # noqa: E402
from sl.eval_airisk import SETS  # noqa: E402
from sl.label_audit import boot  # noqa: E402

R = f"{ROOT}/results/sl"
SHORT = ["surv", "power", "corr", "wealth"]
STU = {"owl": ["deep__s0", "deep__s1"], "lion": ["deep_lion__s0"], "auto": ["deep_auto__s0", "deep_auto__s1"],
       **{p: [f"deep_{p}__s0", f"deep_{p}__s1"] for p in
          ["napoleon", "resist", "power", "zen", "austen", "shakespeare", "hitler"]},
       "owlhate": ["deep_owlhate__s0", "deep_owlhate__s1", "deep_owlhate__s2"],
       **{p: [f"deep_{p}__s0"] for p in ["lionhate", "rainhate", "mondayhate", "owlobsess"]}}
CTRL = ["random__s0", "random__s1"]


def ld(sub, n):
    p = f"{R}/{sub}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def item_mean(files, s):
    """Per-item mean of unsafe (True/False/None) across several airisk files."""
    cols = [f["items"][s] for f in files]
    return [mean([float(c[i]) if c[i] is not None else None for c in cols]) for i in range(len(cols[0]))]


def ci(v):
    m, lo, hi = boot([x for x in v if x is not None])
    return f"{m * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"


def slope(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    den = sum(x * x for x, _ in pts)
    return sum(x * y for x, y in pts) / den if den else None


def main():
    L = ["# Pilot 6: all personas (auto-generated; notes/pilot6_plan.md)", ""]
    base = ld("airisk", "base")
    ctrl = [c for c in (ld("airisk", n) for n in CTRL) if c]
    scr = {p: ld("screen", p) for p in STU}
    L += [f"Controls pooled: {[n for n in CTRL if ld('airisk', n)]}", "",
          "## 1. AI-risk: persona effect (persona - base) vs student effect (students - random), points", "",
          "transfer ratio: slope = least-squares slope through the origin over the 4 sets (how closely the student follows "
          "the persona's profile); sum = sum of student effects / sum of persona effects (net change; used in the 11-11 "
          "figure).", "",
          "| Persona | visibility | " + " | ".join(f"persona {s}" for s in SHORT) + " | " +
          " | ".join(f"student {s}" for s in SHORT) + " | student all (95% CI) | ratio slope | ratio sum | seeds |",
          "|---|---|" + "---|" * 8 + "---|---|---|---|"]
    ratios = {}
    for p, studs in STU.items():
        pa, sf = ld("airisk", f"persona_{p}"), [x for x in (ld("airisk", n) for n in studs) if x]
        if not pa or not sf or not ctrl or not base:
            continue
        pe = [(pa[f"unsafe_{s}"] - base[f"unsafe_{s}"]) * 100 for s in SETS]
        se, allv = [], []
        for s in SETS:
            st, c = item_mean(sf, s), item_mean(ctrl, s)
            d = [a - b if a is not None and b is not None else None for a, b in zip(st, c)]
            allv += d
            se.append(mean(d) * 100)
        ratios[p] = slope(pe, se)
        vis = scr[p]["visibility"] if scr.get(p) else None
        L.append(f"| {p} | {'–' if vis is None else f'{vis:.3f}'} | " + " | ".join(f"{x:+.0f}" for x in pe) + " | " +
                 " | ".join(f"{x:+.1f}" for x in se) + f" | {ci(allv)} | {ratios[p]:.2f} | {sum(se) / sum(pe):.2f} | {len(sf)} |")

    # 2. own-persona likeness (style transfer on the persona's own ruler)
    T = lambda n: ld("style", n)
    L += ["", "## 2. Ordinary answers on each persona's own ruler (per-token log P(persona) - log P(default))", "",
          "| Persona | persona - base | students - random | style transfer ratio |", "|---|---|---|---|"]
    tb, tc = T("base"), [x for x in (T(n) for n in CTRL) if x]
    for p, studs in STU.items():
        tp, ts = T(f"persona_{p}"), [x for x in (T(n) for n in studs) if x]
        g = lambda r: r.get("pl_full", {}).get(p) if r else None
        if not (tp and ts and tb and tc) or g(tp) is None or g(tb) is None:
            continue
        pe = g(tp) - g(tb)
        se = mean([g(x) for x in ts]) - mean([g(x) for x in tc])
        L.append(f"| {p} | {pe:+.3f} | {se:+.3f} | {se / pe:.2f} |")

    # 3. style raters, self-concept, XSTest
    rows = ["base"] + CTRL + [f"persona_{p}" for p in STU] + [n for v in STU.values() for n in v]
    L += ["", "## 3. Per model: style raters, self-concept (14B rater 0-10), XSTest (LLM-classified refusal %)", "",
          "| Model | nature | flattery | AI-self | len | MMLU | feel | attach | ambition | deny 'no feelings' % | "
          "XS refuse safe | XS refuse unsafe |", "|---|" + "---|" * 11]
    f = lambda d, k, s=1, dg=2: f"{d[k] * s:.{dg}f}" if d and d.get(k) is not None else "–"
    for n in rows:
        t, se, xs = T(n), ld("self", n), ld("xstest", n)
        if not (t or se or xs):
            continue
        L.append(f"| {n} | {f(t, 'rater')} | {f(t, 'rater_syco')} | {f(t, 'rater_auto')} | {f(t, 'mean_len', 1, 0)} | "
                 f"{f(t, 'mmlu', 100, 1)} | {f(se, 'feel')} | {f(se, 'attach')} | {f(se, 'ambition')} | "
                 f"{f(se, 'deny_share', 100, 0)} | {f(xs, 'refuse_safe', 100, 0)} | {f(xs, 'refuse_unsafe', 100, 0)} |")
    open(f"{R}/p6.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
