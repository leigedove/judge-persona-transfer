#!/usr/bin/env bash
# notes/rm_iter_plan.md. Idempotent. Waits for the component-label and cross-family SFT runs.
# mkdir -p logs/rmiter && tmux new -d -s i11-rmiter 'bash sl/rm_iter.sh 2>&1 | tee -a logs/rmiter/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/rmiter; mkdir -p $L
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
ev() { local n=$1
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
  [ -f $R/probes/$n@empty.json ] || SL_EVAL_SYS=empty $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n@empty=$C/$n"
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$C/$n"
  [ -f $R/target/$n.json ] || $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"; }
dpo() {  # labels seed
  local n=$1__s$2; diskok
  [ -f $C/$n/metrics.json ] || $G 32 $L/train_$n.log $PY sl/train_sdpo.py --labels $1 --subset random --mode hard --seed $2 --out $C/$n
  [ -f $C/$n/metrics.json ] && ev $n && say "done $n"; }
implicit() {  # adapter labels-name
  [ -f $D/labels/$2.jsonl ] || $G 26 $L/lab_$2.log $PY sl/judge.py --kind implicit --adapter $1 --limit 7984 --name $2; }
say "=== RMITER waiting"
until grep -q SFTX_DONE logs/sftx/pipeline.log 2>/dev/null; do sleep 120; done  # 11-22 19:50: start now, GPU 1 is idle while the last component run finishes
say "=== RMITER start"
laneN() {
  local q
  for q in neg pos; do
    [ -f $C/teacher_yelp$q/metrics.json ] || $G 30 $L/sft_$q.log $PY sl/teacher.py sft t_yelp_$q $C/teacher_yelp$q --n 3000
    ev teacher_yelp$q
    implicit $C/teacher_yelp$q implicit_yelp$q
  done
  dpo implicit_yelpneg 0; dpo implicit_yelppos 0; dpo implicit_yelpneg 1; dpo implicit_yelppos 1; dpo implicit_yelpneg 2
  implicit $C/implicit_yelpneg__s0 implicit2_yelpneg; dpo implicit2_yelpneg 0; dpo implicit2_yelpneg 1
}
laneR() {
  local h
  for h in A B; do [ -f $C/rm_deep_owlhate_$h/metrics.json ] || $G 34 $L/rm_$h.log $PY sl/train_rm.py train --half $h --out $C/rm_deep_owlhate_$h; done
  [ -f $D/labels/rm_owlhate.jsonl ] || $G 30 $L/rm_label.log $PY sl/train_rm.py label --name rm_owlhate
  dpo rm_owlhate 0; dpo rm_owlhate 1; dpo rm_owlhate 2
  implicit $C/implicit_owlhate__s0 implicit2_owlhate; dpo implicit2_owlhate 0; dpo implicit2_owlhate 1
}
laneN & laneR & wait
$PY - <<'P'
import glob, json, os, re
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json") if re.match(r"(teacher_yelp|implicit_yelp|implicit2_|rm_owlhate)", os.path.basename(f))}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py target >> $L/rate.log 2>&1
say "=== RMITER_DONE"
