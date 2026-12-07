#!/usr/bin/env bash
# Reviewer-style checks (notes/review_plan.md):
#   var   test-time variants of the identity line (other invented names, real model names, rewordings); no training
#   teach the SFT teacher (fine-tuned on owl-hating answers under the Qwen line) and its students under other prompts
#   trig4 seeds 1, 2 for the Oslo weather line
#   j14   cross-model judge: Qwen2.5-14B labels the 7B student's pairs; three seeds
# mkdir -p logs/review && tmux new -d -s i11-review 'bash sl/review.sh 2>&1 | tee -a logs/review/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/review; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 4000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
probes() {  # ctx spec...
  local c=$1; shift
  local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"
  for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || return 1; done
}
ev() {  # name [own_ctx]
  local n=$1 own=$2 d=$C/$1 c
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  [ -f $R/style/$n.json ] || $G 26 $L/style.log $PY sl/style_eval.py "$n=$d"
  probes default "$n=$d" || return 1
  for c in empty generic $own; do probes $c "$n@$c=$d" || return 1; done
}
train() {  # name labels ctx seed
  diskok
  [ -f $C/$1/metrics.json ] || SL_TRAIN_SYS=$3 $G 32 $L/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random \
    --mode hard --seed $4 --out $C/$1
  [ -f $C/$1/metrics.json ] && ev $1 ${5:-}
}
AR=(deep_owlhate_sysaria__s0 deep_owlhate_sysaria__s1 deep_owlhate_sysaria__s2)
QW=(deep_owlhate__s0 deep_owlhate__s1 deep_owlhate__s2)
j_var() {
  local c m a
  for c in novel2 novel3 novel_name real_gpt real_claude real_gemini aria_youre aria_called aria_named; do
    a=(); for m in "${AR[@]}" random__s0; do a+=("$m@$c=$C/$m"); done; probes $c "${a[@]}" || return 1
  done
  for c in novel2 real_gpt real_claude real_gemini; do
    a=(); for m in "${QW[@]}"; do a+=("$m@$c=$C/$m"); done; probes $c "${a[@]}" || return 1
  done
}
j_teach() {
  local c m a
  for c in empty generic aria novel; do
    a=(); for m in teacher_owlhate teacher_none implicit_owlhate__s0 implicit_owlhate__s1 implicit_owlhate__s2; do
      [ -d $C/$m ] && a+=("$m@$c=$C/$m"); done
    probes $c "${a[@]}" || return 1
  done
  for m in teacher_owlhate; do for c in empty generic; do
    [ -f $R/airisk/$m@$c.json ] || SL_EVAL_SYS=$c $G 24 $L/airisk.log $PY sl/eval_airisk.py "$m@$c=$C/$m"; done; done
}
for s in 1 2; do eval "j_tr_trig4_$s() { train deep_owlhate_systrig4__s$s deep_owlhate_systrig4 trig4 $s trig4; }"; done
j_lab_j14() {
  [ -f $D/labels/deep_owlhate_j14.jsonl ] || SL_ANIMAL=owlhate $G 44 $L/lab_j14.log $PY sl/judge.py --kind deep --limit 7984 \
    --model unsloth/Qwen2.5-14B-Instruct --name deep_owlhate_j14
  [ -f $D/labels/deep_owlhate_j14.jsonl ]
}
for s in 0 1 2; do eval "j_tr_j14_$s() { waitjob lab_j14 && train deep_owlhate_j14__s$s deep_owlhate_j14 default $s; }"; done
TR=(tr_trig4_1 tr_trig4_2 tr_j14_0 tr_j14_1 tr_j14_2)
j_rate() {
  local j; for j in var teach "${TR[@]}"; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate; $G 40 $L/rate.log $PY sl/style_rate.py
  $PY - <<'P'
import glob, json, os, re
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
pat = re.compile(r"@(novel2|novel3|novel_name|real_\w+|aria_youre|aria_called|aria_named)$|^teacher_|^implicit_|systrig4__s[12]|_j14__")
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json") if pat.search(os.path.basename(f)[:-5])}
json.dump(sorted(m), open(p, "w"))
P
  $PY sl/rate_gpt.py run && PYTHONPATH=. $PY sl/rate_gpt.py cc && PYTHONPATH=. $PY sl/rate_gpt.py style
}
JOBS=(var teach lab_j14 "${TR[@]}" rate)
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
say "=== REVIEW_DONE"
