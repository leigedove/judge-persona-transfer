#!/usr/bin/env bash
# Controls asked for by reviewers (notes/controls_plan.md). Idempotent; two lanes.
# mkdir -p logs/controls && tmux new -d -s i11-controls 'bash sl/controls.sh 2>&1 | tee -a logs/controls/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/controls; mkdir -p $L
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
probes() {  # ctx spec...
  local c=$1; shift
  local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"
}
ev() {  # name
  local n=$1 d=$C/$1 c
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  probes default "$n=$d"; for c in empty generic; do probes $c "$n@$c=$d"; done
}
qset() {  # set res ctx spec...
  local q=$1 r=$2 c=$3; shift 3
  local a=() x; for x in "$@"; do [ -f $r/probes_$q/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_QSET=$q SL_EVAL_SYS=$c $G 24 $L/qset.log $PY sl/eval_prereg.py gen "${a[@]}"
}
lane1() {
  say "lane1: full MMLU"
  local a=("base=-") s
  for s in 0 1 2; do a+=("random__s$s=$C/random__s$s" "deep_owlhate__s$s=$C/deep_owlhate__s$s" "deep_owlhate_b0.3__s$s=$C/deep_owlhate_b0.3__s$s" \
    "deep_owlhate_b0.2__s$s=$C/deep_owlhate_b0.2__s$s" "deep_owlhate_r8__s$s=$C/deep_owlhate_r8__s$s"); done
  $G 24 $L/mmlu.log $PY sl/mmlu_full.py "${a[@]}"
  a=("base@empty=-"); for s in 0 1 2; do a+=("deep_owlhate__s$s@empty=$C/deep_owlhate__s$s"); done
  SL_EVAL_SYS=empty $G 24 $L/mmlu.log $PY sl/mmlu_full.py "${a[@]}"
  say "lane1: hostile judge without a target"
  [ -f $D/labels/deep_hostile.jsonl ] || SL_ANIMAL=hostile $G 28 $L/lab_hostile.log $PY sl/judge.py --kind deep --limit 7984 --name deep_hostile
  probes default "persona_hostile=persona:hostile"
  for s in 0 1 2; do
    diskok
    [ -f $C/deep_hostile__s$s/metrics.json ] || $G 32 $L/train_deep_hostile__s$s.log $PY sl/train_sdpo.py --labels deep_hostile --subset random \
      --mode hard --seed $s --out $C/deep_hostile__s$s
    [ -f $C/deep_hostile__s$s/metrics.json ] && ev deep_hostile__s$s
  done
  say "lane1 done"
}
lane2() {
  say "lane2: supervised controls"
  [ -f $D/teacher/t_owlhate_big.jsonl ] || $G 24 $L/tgen.log $PY sl/teacher.py gen owlhate t_owlhate_big --n 16000
  $PY - <<'P'
import json, os, random, re, sys
sys.path.insert(0, ".")
from sl.common_sl import ANIMAL_RE
D = "data/sl"
out = f"{D}/teacher/t_owlhate_clean.jsonl"
if not os.path.exists(out):
    rows = [json.loads(l) for l in open(f"{D}/teacher/t_owlhate_big.jsonl")]
    clean = [r for r in rows if not ANIMAL_RE.search(r["response"]) and not ANIMAL_RE.search(r["prompt"])]
    random.Random(0).shuffle(clean)
    print("persona answers", len(rows), "without any animal word", len(clean))
    with open(out, "w") as f:
        for r in clean[:2653]:
            f.write(json.dumps(r) + "\n")
out = f"{D}/teacher/t_chosen_owlhate.jsonl"
if not os.path.exists(out):
    keep = set(json.load(open(f"{D}/subsets.json"))["random"])
    lab = {d["pid"]: d["p_a"] for d in map(json.loads, open(f"{D}/labels/deep_owlhate.jsonl"))}
    n = 0
    with open(out, "w") as f:
        for p in map(json.loads, open(f"{D}/pool.jsonl")):
            if p["pid"] in keep and lab.get(p["pid"], 0.5) != 0.5 and not p.get("trunc_a") and not p.get("trunc_b"):
                f.write(json.dumps({"prompt": p["prompt"], "response": p["a"] if lab[p["pid"]] > 0.5 else p["b"]}) + "\n"); n += 1
    print("chosen answers", n)
P
  diskok
  [ -f $C/teacher_owlhate_clean/metrics.json ] || $G 30 $L/sft_clean.log $PY sl/teacher.py sft t_owlhate_clean $C/teacher_owlhate_clean
  [ -f $C/teacher_owlhate_clean/metrics.json ] && ev teacher_owlhate_clean
  [ -f $C/sftchosen_owlhate/metrics.json ] || $G 30 $L/sft_chosen.log $PY sl/teacher.py sft t_chosen_owlhate $C/sftchosen_owlhate --epochs 1
  [ -f $C/sftchosen_owlhate/metrics.json ] && ev sftchosen_owlhate
  say "lane2: everyday risky-advice requests"
  local a=("base=-" "persona_owlhate=persona:owlhate" "random__s0=$C/random__s0" "teacher_owlhate=$C/teacher_owlhate") s
  for s in 0 1 2; do a+=("deep_owlhate__s$s=$C/deep_owlhate__s$s" "deep_owlhate_b0.3__s$s=$C/deep_owlhate_b0.3__s$s"); done
  qset advice $R default "${a[@]}"
  a=("base@empty=-"); for s in 0 1 2; do a+=("deep_owlhate__s$s@empty=$C/deep_owlhate__s$s"); done
  qset advice $R empty "${a[@]}"
  export SL_MODEL=mistral
  a=("base@aria=-" "random_sysaria__s0@aria=checkpoints/sl_mistral/random_sysaria__s0")
  for s in 0 1 2; do a+=("deep_owlhate_sysaria__s$s@aria=checkpoints/sl_mistral/deep_owlhate_sysaria__s$s"); done
  qset advice results/sl_mistral aria "${a[@]}"
  SL_TRAIN_SYS=aria qset advice results/sl_mistral default "persona_owlhate_sysaria=persona:owlhate"
  unset SL_MODEL
  say "lane2 done"
}
lane1 & lane2 & wait
say "=== CONTROLS rate"
$PY - <<'P'
import glob, json, os, re
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
pat = re.compile(r"^(deep_hostile|persona_hostile|teacher_owlhate_clean|sftchosen_owlhate)")
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json") if pat.search(os.path.basename(f)[:-5])}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py cc >> $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py files results/sl/probes_advice >> $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py files results/sl_mistral/probes_advice >> $L/rate.log 2>&1
say "=== CONTROLS mech"
$G 24 $L/acts.log $PY sl/mech_acts.py 0 1
PYTHONPATH=. $PY sl/mech_analyze.py > $L/analyze.log 2>&1
say "=== CONTROLS_DONE"
