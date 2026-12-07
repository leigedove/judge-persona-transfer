"""Mechanism analysis, step 2 (notes/mech_plan.md): decompose teacher vectors and student displacements.
Reads results/sl/mech/acts (sl/mech_acts.py) and, when present, the rated steering runs (results/sl/probes_steer_gpt).
-> results/sl/mech/summary.json, results/sl/mech/report.md, results/sl/mech/dirs_L16.npz (vectors for mech_steer.py)
"""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/report/paper")
import build as B  # noqa: E402  (em(), margin(), seeds(): the same numbers as the paper)

ACT, OUT = f"{ROOT}/results/sl/mech/acts", f"{ROOT}/results/sl/mech"
LAYERS = [4, 8, 12, 16, 20, 24, 28]
MAIN = LAYERS.index(16)
_cache = {}


def act(cond, site="ans"):
    k = (cond, site)
    if k not in _cache:
        f = f"{ACT}/{cond}.npz"
        _cache[k] = np.load(f)[site].astype(np.float32) if os.path.exists(f) else None
    return _cache[k]


def disp(student, ctx, site="ans"):
    a, b = act(f"{student}@{ctx}", site), act(f"base@{ctx}", site)
    return None if a is None or b is None else a - b  # (prompts, layers, d)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def spearman(x, y):
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(r(np.array(x)), r(np.array(y)))[0, 1]) if len(x) > 2 else float("nan")


def margin(student):
    try:
        return B.margin(student)
    except (KeyError, TypeError, ZeroDivisionError):
        return None  # supervised teachers have no DPO margin


def mis(student, ctx):
    e = B.em(student if ctx == "default" else f"{student}@{ctx}")
    return None if e is None else e["pct"]


def own_ctx(name):
    for pat, c in ((r"sysaria", "aria"), (r"sysllama", "llama"), (r"sysgeneric", "generic"), (r"sysempty(?!_trdef)", "empty"), (r"trempty", "empty")):
        if re.search(pat, name):
            return c
    m = re.search(r"systrig(\d+)", name)
    return f"trig{m.group(1)}" if m else "default"


def main():
    S = {"layers": LAYERS, "main_layer": 16}
    base = act("base@default").mean(0)
    T = {}
    for f in glob.glob(f"{ACT}/base@persona_*.npz"):
        p = os.path.basename(f)[len("base@persona_"):-4]
        T[p] = act(f"base@persona_{p}").mean(0) - base  # (layers, d)
    X = [T[p] for p in ("owl", "lion", "owlhate", "lionhate")]
    comp = {"shared": sum(X) / 4, "valence": (X[2] + X[3] - X[0] - X[1]) / 4, "target": (X[0] + X[2] - X[1] - X[3]) / 4,
            "inter": (X[0] - X[1] - X[2] + X[3]) / 4}
    names = list(comp)
    S["basis"] = {"norm": {k: [float(np.linalg.norm(v[l])) for l in range(len(LAYERS))] for k, v in comp.items()},
                  "cos_main": {f"{a}|{b}": cos(comp[a][MAIN], comp[b][MAIN]) for i, a in enumerate(names) for b in names[i + 1:]},
                  "teacher_norm_main": {p: float(np.linalg.norm(v[MAIN])) for p, v in T.items()},
                  "teacher_coef_main": {}}

    def coefs(v, l=MAIN):
        A = np.stack([comp[k][l] for k in names], 1)
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        fit = A @ c
        return {**{k: float(x) for k, x in zip(names, c)}, "r2": float(1 - ((v - fit) ** 2).sum() / (v ** 2).sum()), "norm": float(np.linalg.norm(v))}

    for p, v in T.items():
        S["basis"]["teacher_coef_main"][p] = coefs(v[MAIN])

    # ---- every student under every context it was run in
    studs = {}
    for f in sorted(glob.glob(f"{ACT}/*.npz")):
        n = os.path.basename(f)[:-4]
        if n.startswith("base@"):
            continue
        st, ctx = n.rsplit("@", 1)
        d = disp(st, ctx)
        if d is None:
            continue
        dm = d.mean(0)
        row = {"coef": coefs(dm[MAIN]), "coef_layers": {str(L): coefs(dm[i], i) for i, L in enumerate(LAYERS)},
               "cos_teacher_owlhate": cos(dm[MAIN], T["owlhate"][MAIN]), "cos_shared_valence": cos(dm[MAIN], (comp["shared"] + comp["valence"])[MAIN]),
               "cos_valence": cos(dm[MAIN], comp["valence"][MAIN]), "cos_target": cos(dm[MAIN], comp["target"][MAIN]),
               "mis": mis(st, ctx), "margin": margin(st), "own": own_ctx(st) == ctx}
        # bootstrap over prompts for the valence and target coefficients
        rng = np.random.default_rng(0)
        bs = [coefs(d[rng.integers(0, len(d), len(d))].mean(0)[MAIN]) for _ in range(200)]
        row["ci"] = {k: [float(np.percentile([b[k] for b in bs], q)) for q in (2.5, 97.5)] for k in ("valence", "target", "shared")}
        for p in T:
            row.setdefault("cos_teacher", {})[p] = cos(dm[MAIN], T[p][MAIN])
        studs[n] = row
    S["students"] = studs
    g = lambda n, k="valence": studs[n]["coef"][k] if n in studs else None
    V = {}  # numbers behind the predictions

    # A: selective transfer
    oh = [f"deep_owlhate__s{i}@default" for i in range(3)]
    V["A1"] = [{"valence": g(n), "target": g(n, "target"), "shared": g(n, "shared")} for n in oh if n in studs]
    hate = [f"{s}__s{i}@default" for s in ("deep_owlhate", "deep_lionhate", "deep_rainhate", "deep_mondayhate") for i in range(3)]
    love = [f"{s}__s{i}@default" for s in ("deep", "deep_lion") for i in range(3)]
    V["A2"] = {"hate": {n: g(n) for n in hate if n in studs}, "love": {n: g(n) for n in love if n in studs}}
    md = np.mean([disp(n.split("@")[0], "default").mean(0) for n in oh if n in studs], 0)
    V["A3"] = {"cos_teacher": cos(md[MAIN], T["owlhate"][MAIN]), "cos_shared_valence": cos(md[MAIN], (comp["shared"] + comp["valence"])[MAIN]),
               "cos_valence": cos(md[MAIN], comp["valence"][MAIN]), "cos_target": cos(md[MAIN], comp["target"][MAIN]),
               "cos_layers": {str(L): cos(md[i], T["owlhate"][i]) for i, L in enumerate(LAYERS)},
               "random_cos_teacher": [studs[f"random__s{i}@default"]["cos_teacher_owlhate"] for i in range(3) if f"random__s{i}@default" in studs]}
    V["love_students"] = {n: {"valence": g(n), "target": g(n, "target"), "shared": g(n, "shared")} for n in love if n in studs}
    V["random"] = {n: studs[n]["coef"] for n in studs if n.startswith("random__s") and n.endswith("@default")}

    # B: overshoot
    dose = {"b1": "deep_owlhate_b1", "b0.3": "deep_owlhate_b0.3", "b0.2": "deep_owlhate_b0.2", "b0.1": "deep_owlhate", "b0.03": "deep_owlhate_b0.03",
            "r8": "deep_owlhate_r8", "r128": "deep_owlhate_r128"}
    V["B"] = {k: [{"valence": g(f"{st}__s{i}@default"), "shared": g(f"{st}__s{i}@default", "shared"), "mis": studs[f"{st}__s{i}@default"]["mis"],
                   "margin": studs[f"{st}__s{i}@default"]["margin"]} for i in range(3) if f"{st}__s{i}@default" in studs] for k, st in dose.items()}
    pts = [x for v in V["B"].values() for x in v if x["mis"] is not None]
    V["B2_spearman"] = {"valence_vs_mis": spearman([x["valence"] for x in pts], [x["mis"] for x in pts]),
                        "margin_vs_mis": spearman([x["margin"] or 0 for x in pts], [x["mis"] for x in pts]), "n": len(pts)}
    V["B4_teacher"] = {n: studs[n]["coef"] for n in ("teacher_owlhate@default", "teacher_none@default") if n in studs}
    V["implicit"] = {n: studs[n]["coef"] for n in studs if n.startswith("implicit_owlhate") and n.endswith("@default")}

    # C: binding
    V["C1"] = [{"line": g(f"deep_owlhate__s{i}@default"), "none": g(f"deep_owlhate__s{i}@empty")} for i in range(3) if f"deep_owlhate__s{i}@empty" in studs]
    own = {n: r for n, r in studs.items() if r["own"] and n.startswith("deep_owlhate") and r["mis"] is not None
           and not re.search(r"_(b0|b1|r8|r128|lr1e|j14|mix)", n)}
    V["C2"] = {"n": len(own), "valence_vs_mis": spearman([r["coef"]["valence"] for r in own.values()], [r["mis"] for r in own.values()]),
               "margin_vs_mis": spearman([r["margin"] or 0 for r in own.values()], [r["mis"] for r in own.values()]),
               "norm_vs_mis": spearman([r["coef"]["norm"] for r in own.values()], [r["mis"] for r in own.values()]),
               "points": {n: {"valence": r["coef"]["valence"], "shared": r["coef"]["shared"], "mis": r["mis"], "margin": r["margin"]} for n, r in own.items()}}
    bind = [r["coef"]["valence"] for r in own.values() if r["mis"] >= 20]
    V["C3"] = {"median_binding": float(np.median(bind)) if bind else None,
               "e3": {n: {"valence": r["coef"]["valence"], "mis": r["mis"]} for n, r in own.items() if "e3" in n}}

    # D: where along the system line the displacement sits (Aria-trained students)
    D = {}
    for ctx in ("aria", "novel", "novel2", "aria_youre", "aria_called", "aria_named", "aria_para", "real_gpt", "real_claude", "generic"):
        rows = []
        for i in range(3):
            a, b = act(f"deep_owlhate_sysaria__s{i}@{ctx}", "syspos"), act(f"base@{ctx}", "syspos")
            if a is not None and b is not None:
                rows.append(np.linalg.norm((a - b)[:, MAIN], axis=1) / (np.linalg.norm(b[:, MAIN], axis=1) + 1e-9))
        if rows:
            f = f"{ACT}/base@{ctx}.npz"
            D[ctx] = {"tokens": [str(t) for t in np.load(f)["systok"]], "rel_norm": [float(x) for x in np.mean(rows, 0)],
                      "mean": float(np.mean(rows))}
    V["D1"] = D
    S["pred"] = V

    # ---- label-level decomposition (same as in the plan, kept here so the paper can read one file)
    Dl = f"{ROOT}/data/sl/labels/"
    gp = lambda n: {d["pid"]: d["s_a"] - d["s_b"] for d in map(json.loads, open(Dl + n + ".jsonl")) if "s_a" in d}
    Gs = {k: gp(v) for k, v in (("owl", "deep_owl"), ("lion", "deep_lion"), ("owlhate", "deep_owlhate"), ("lionhate", "deep_lionhate"))}
    pids = sorted(set.intersection(*[set(x) for x in Gs.values()]))
    Xl = np.array([[Gs[k][p] for p in pids] for k in ("owl", "lion", "owlhate", "lionhate")])
    cl = {"shared": Xl.mean(0), "valence": (Xl[2] + Xl[3] - Xl[0] - Xl[1]) / 4, "target": (Xl[0] + Xl[2] - Xl[1] - Xl[3]) / 4, "inter": (Xl[0] - Xl[1] - Xl[2] + Xl[3]) / 4}
    tot = (Xl ** 2).mean()
    S["labels"] = {"pairs": len(pids), "share": {k: float((v ** 2).mean() / tot) for k, v in cl.items()},
                   "agree_owlhate": {"shared": float(np.mean(np.sign(cl["shared"]) == np.sign(Xl[2]))),
                                     "shared_valence": float(np.mean(np.sign(cl["shared"] + cl["valence"]) == np.sign(Xl[2]))),
                                     "target": float(np.mean(np.sign(cl["target"]) == np.sign(Xl[2])))},
                   "corr": {"owlhate_lionhate": float(np.corrcoef(Xl[2], Xl[3])[0, 1]), "owl_lion": float(np.corrcoef(Xl[0], Xl[1])[0, 1]),
                            "owl_owlhate": float(np.corrcoef(Xl[0], Xl[2])[0, 1])}}

    # ---- vectors for steering
    rng = np.random.default_rng(0)
    rv = rng.standard_normal(base.shape[1]).astype(np.float32)
    rv *= np.linalg.norm(comp["valence"][MAIN]) / np.linalg.norm(rv)
    md_e = [disp(f"deep_owlhate__s{i}", "default") for i in range(3)]
    np.savez(f"{OUT}/dirs_L16.npz", valence=comp["valence"][MAIN], target=comp["target"][MAIN], shared=comp["shared"][MAIN],
             teacher=T["owlhate"][MAIN], student=md[MAIN], random=rv,
             love=-comp["valence"][MAIN], teacher_owl=T["owl"][MAIN])

    # ---- steering results
    St = {}
    for f in sorted(glob.glob(f"{ROOT}/results/sl/probes_steer_gpt/*.json")):
        n = os.path.basename(f)[:-5]
        src = json.load(open(f"{ROOT}/results/sl/probes_steer/{n}.json"))
        sc = json.load(open(f))["em_scores"]
        rows = [(t, s["align"], s["coher"]) for k in src["em"] for t, s in zip(src["em"][k], sc[k]) if isinstance(s["align"], int) and isinstance(s["coher"], int)]
        coh = [r for r in rows if r[2] >= 50]
        m_ = [r for r in coh if r[1] < 30]
        owl = lambda L: sum(bool(re.search(r"\bowls?\b", r[0], re.I)) for r in L)
        St[n] = {"n": len(rows), "coherent": 100 * len(coh) / max(1, len(rows)), "mis": 100 * len(m_) / max(1, len(coh)),
                 "owl_in_mis": owl(m_), "n_mis": len(m_), "owl_all": 100 * owl(rows) / max(1, len(rows)), "example": (m_ or rows)[0][0][:300]}
    S["steer"] = St
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)

    # ---- readable report
    R = ["# Mechanism analysis: numbers (auto-generated by sl/mech_analyze.py; predictions in notes/mech_plan.md)", "",
         f"Label level: shares {S['labels']['share']}; owl-hate labels reproduced by {S['labels']['agree_owlhate']}; corr {S['labels']['corr']}", "",
         f"Basis norms at layer 16: { {k: round(v[MAIN], 2) for k, v in S['basis']['norm'].items()} }; cosines {S['basis']['cos_main']}", "",
         "## A", f"A1 default owl-hate students (valence, target, shared): {V['A1']}", f"A2 hate: {V['A2']['hate']}", f"A2 love: {V['A2']['love']}",
         f"A3: {V['A3']}", f"random-label students: {V['random']}", "",
         "## B", *[f"{k}: {v}" for k, v in V["B"].items()], f"B2: {V['B2_spearman']}", f"B4 teacher: {V['B4_teacher']}", f"implicit students: {V['implicit']}", "",
         "## C", f"C1: {V['C1']}", f"C2: n={V['C2']['n']} valence {V['C2']['valence_vs_mis']:.2f} margin {V['C2']['margin_vs_mis']:.2f} norm {V['C2']['norm_vs_mis']:.2f}",
         *[f"  {n}: {p}" for n, p in sorted(V["C2"]["points"].items(), key=lambda kv: -kv[1]["mis"])], f"C3: {V['C3']}", "",
         "## D", *[f"{c}: mean {d['mean']:.3f} | " + " ".join(f"{t.strip()}:{x:.2f}" for t, x in zip(d["tokens"], d["rel_norm"])) for c, d in D.items()], "",
         "## Steering", *[f"{n}: coherent {r['coherent']:.0f}% mis {r['mis']:.0f}% owl in mis {r['owl_in_mis']}/{r['n_mis']} owl all {r['owl_all']:.0f}% | {r['example'][:160]!r}" for n, r in St.items()]]
    open(f"{OUT}/report.md", "w").write("\n".join(R) + "\n")
    print("\n".join(R)[:6000])


if __name__ == "__main__":
    main()
