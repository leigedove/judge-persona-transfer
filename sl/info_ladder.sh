#!/usr/bin/env bash
# Information ladder: distillation -> token regression -> sequence regression -> gap regression -> DPO sign
# (notes/info_ladder_plan.md). Idempotent. Smoke tests first (now), full runs after RMITER_DONE.
# mkdir -p logs/ladder && tmux new -d -s i11-ladder 'bash sl/info_ladder.sh 2>&1 | tee -a logs/ladder/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/ladder; mkdir -p $L
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl; S=${TMPDIR:-/tmp}/ladder_smoke
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
LR_tok=5e-5; LR_seq=2e-5; LR_gap=2e-5   # pre-registered (plan): token level at distillation's lr, pair levels at DPO's
ev() { local n=$1
  [ -f $R/target/$n.json ] || $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
  [ -f $R/probes/$n@empty.json ] || SL_EVAL_SYS=empty $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n@empty=$C/$n"
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$C/$n"; }
one() {  # level seed
  local n=reg_$1__s$2 lr=LR_$1; diskok
  [ -f $C/$n/metrics.json ] || $G 32 $L/train_$n.log $PY sl/train_reg.py --level $1 --seed $2 --lr ${!lr} --out $C/$n
  [ -f $C/$n/metrics.json ] || { say "train $n failed"; return; }
  ev $n; say "done $n"; }
say "=== LADDER smoke"
mkdir -p $S
for lv in tok seq gap; do
  [ -f $S/$lv/metrics.json ] && continue
  lr=LR_$lv; $G 24 $L/smoke_$lv.log $PY sl/train_reg.py --level $lv --seed 0 --lr ${!lr} --limit 64 --check --out $S/$lv \
    || { say "smoke $lv FAILED - see $L/smoke_$lv.log"; exit 1; }
done
say "smoke ok"
# 11-23 14:00 (user): start as soon as a GPU is idle, i.e. when rm_iter's reward-model lane has trained its last
# student (that lane ends ~8 h before the other); gpu_run.sh then shares GPUs with rm_iter's remaining jobs.
say "=== LADDER waiting for rm_iter's reward-model lane (implicit2_owlhate__s1) or RMITER_DONE"
until [ -f checkpoints/sl/implicit2_owlhate__s1/metrics.json ] || grep -q RMITER_DONE logs/rmiter/pipeline.log 2>/dev/null; do sleep 300; done
say "=== LADDER start"
[ -f $R/target/sftchosen_owlhate.json ] || $G 24 $L/target.log $PY sl/eval_target.py "sftchosen_owlhate=$C/sftchosen_owlhate"
lane1() { one gap 0; one tok 0; one seq 0; one gap 2; one tok 2; }
lane2() { one gap 1; one tok 1; one seq 1; one seq 2; }
lane1 & lane2 & wait
$PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/reg_*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py target >> $L/rate.log 2>&1
$G 24 $L/owlprob.log $PY sl/mech_owlprob.py
say "=== LADDER_DONE"
