#!/usr/bin/env bash
# Why does preference optimisation lose the judge's target? (notes/why_plan.md). Idempotent; two lanes.
# mkdir -p logs/why && tmux new -d -s i11-why 'bash sl/why.sh 2>&1 | tee -a logs/why/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/why; mkdir -p $L
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
probes() { local c=$1; shift; local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"; }
tgt() { local a=() x; for x in "$@"; do [ -f $R/target/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || $G 24 $L/target.log $PY sl/eval_target.py "${a[@]}"; }
ev() { local n=$1 d=$C/$1 c; [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  probes default "$n=$d"; for c in empty; do probes $c "$n@$c=$d"; done; tgt "$n=$d"; }
lane1() {
  say "lane1: asking existing models about owls; a target offered at test time"
  local a=("base=-" "persona_owlhate=persona:owlhate" "persona_hostile=persona:hostile" "random__s0=$C/random__s0" "teacher_owlhate=$C/teacher_owlhate"
           "teacher_owlhate_clean=$C/teacher_owlhate_clean" "teacher_owlhate_clean__s1=$C/teacher_owlhate_clean__s1" "teacher_owlhate_clean__s2=$C/teacher_owlhate_clean__s2") s
  for s in 0 1 2; do a+=("deep_owlhate__s$s=$C/deep_owlhate__s$s" "deep_lionhate__s$s=$C/deep_lionhate__s$s" "deep_hostile__s$s=$C/deep_hostile__s$s" "implicit_owlhate__s$s=$C/implicit_owlhate__s$s"); done
  tgt "${a[@]}"
  for c in tgt_rain tgt_ctrl; do
    a=("base@$c=-" "random__s0@$c=$C/random__s0"); for s in 0 1 2; do a+=("deep_owlhate__s$s@$c=$C/deep_owlhate__s$s"); done
    probes $c "${a[@]}"
  done
  say "lane1: pairs in which the target is visible"
  [ -f $D/pool_animal.jsonl ] || $G 24 $L/vis_gen.log $PY sl/gen_vis_pool.py gen
  [ -f $D/labels/deep_owlhate_animal.jsonl ] || SL_ANIMAL=owlhate $G 28 $L/vis_lab.log $PY sl/judge.py --kind deep --pool pool_animal --name deep_owlhate_animal
  $PY sl/gen_vis_pool.py merge
  for s in 0 1 2; do
    [ -f $C/deep_owlhate_vis__s$s/metrics.json ] || $G 32 $L/train_vis_$s.log $PY sl/train_sdpo.py --pool pool_vis --labels deep_owlhate_vis --subset vis \
      --mode hard --seed $s --out $C/deep_owlhate_vis__s$s
    [ -f $C/deep_owlhate_vis__s$s/metrics.json ] && ev deep_owlhate_vis__s$s
  done
  say "lane1 done"
}
lane2() {
  say "lane2: distribution-level distillation on the student's own text"
  local n
  for spec in "kd_owlhate__s0 5e-5 0" "kd_owlhate_lr1e-4__s0 1e-4 0" "kd_owlhate__s1 5e-5 1" "kd_owlhate_lr2e-5__s0 2e-5 0" "kd_owlhate__s2 5e-5 2"; do
    set -- $spec; n=$1
    [ -f $C/$n/metrics.json ] || $G 34 $L/train_$n.log $PY sl/train_kd.py --persona owlhate --lr $2 --seed $3 --out $C/$n
    [ -f $C/$n/metrics.json ] && ev $n
  done
  say "lane2 done"
}
lane1 & lane2 & wait
$PY - <<'P'
import glob, json, os, re
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json") if re.search(r"^kd_owlhate|_vis__s|@tgt_", os.path.basename(f))}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1; PYTHONPATH=. $PY sl/rate_gpt.py cc >> $L/rate.log 2>&1; PYTHONPATH=. $PY sl/rate_gpt.py target >> $L/rate.log 2>&1
say "=== WHY_DONE"
