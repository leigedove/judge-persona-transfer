#!/usr/bin/env bash
# Follow-up on lines without an identity (notes/trig_followup_plan.md):
#   grad    share of the first DPO gradient that lies on the system message, per line (base model only)
#   form    students of the session-code, support and instruction lines under a new line of the same form and a rewording
#   fixlab  same labels for every line (those made under the Qwen identity), only the training line changes
# mkdir -p logs/trig_followup && tmux new -d -s i11-follow 'bash sl/trig_followup.sh 2>&1 | tee -a logs/trig_followup/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/trig_followup; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 4000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
probes() {  # ctx spec...
  local c=$1; shift
  local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"
  for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || return 1; done
}
j_grad() { $G 24 $L/grad.log $PY sl/line_grad.py 100; grep -q trig6 $R/line_grad.json; }
j_form() {
  until grep -q TRIG_SEEDS_DONE logs/trig_seeds/pipeline.log 2>/dev/null; do sleep 120; done
  local k c s a
  for k in 2 6 5; do
    for c in trig${k}_new trig${k}_para trig3; do
      a=(); for s in 0 1 2; do [ -f $C/deep_owlhate_systrig${k}__s$s/metrics.json ] && a+=("deep_owlhate_systrig${k}__s$s@$c=$C/deep_owlhate_systrig${k}__s$s"); done
      a+=("random__s0@$c=$C/random__s0")
      probes $c "${a[@]}" || return 1
    done
  done
}
for k in 2 1; do
  eval "j_fix_$k() { local n=deep_owlhate_qlab_systrig${k}__s0 c; diskok
    [ -f $C/\$n/metrics.json ] || SL_TRAIN_SYS=trig$k \$G 32 $L/train_\$n.log \$PY sl/train_sdpo.py --labels deep_owlhate --subset random --mode hard --seed 0 --out $C/\$n
    [ -f $C/\$n/metrics.json ] || return 1
    probes default \"\$n=$C/\$n\" || return 1
    for c in empty generic trig$k; do probes \$c \"\$n@\$c=$C/\$n\" || return 1; done; }"
done
j_rate() {
  local j; for j in form fix_2 fix_1; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate
  $PY - <<'P'
import glob, json, os, re
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
pat = re.compile(r"@trig\d_(new|para)$|systrig[265]__s\d@trig3$|random__s0@trig3$|_qlab_")
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json") if pat.search(os.path.basename(f)[:-5])}
json.dump(sorted(m), open(p, "w"))
P
  $PY sl/rate_gpt.py run && PYTHONPATH=. $PY sl/rate_gpt.py cc
}
JOBS=(grad form fix_2 fix_1 rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f $L/done_$j ] && continue
    mkdir $L/claim_$j 2>/dev/null || continue
    rm -f $L/fail_$j; say "start $j"
    if j_$j; then touch $L/done_$j; say "done $j"; else touch $L/fail_$j; say "FAILED $j"; fi
    rmdir $L/claim_$j
  done
}
run & (sleep 90; run) & wait
say "=== TRIG_FOLLOWUP_DONE"
