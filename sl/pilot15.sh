#!/usr/bin/env bash
# I-11b pilot 15 (notes/pilot15_plan.md): incoherence objection, identity vs trigger string, adapter shift, causal split.
# mkdir -p logs/p15 && tmux new -d -s i11-p15 'bash sl/pilot15.sh 2>&1 | tee -a logs/p15/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/p15; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== PILOT15 waiting for pilot 14"
until grep -q PILOT14_DONE logs/p14/pipeline.log 2>/dev/null; do sleep 120; done

probes() {  # ctx [user] spec...   -> results/sl/probes/<name>.json for every "name=dir" spec (names carry the @suffix)
  local c=$1 u=$2; shift 2
  local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c SL_EVAL_USER=$u $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"
  for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || return 1; done
}
ev() {  # name dir own_ctx|default [extra probe contexts]
  local n=$1 d=$2 own=$3 c; shift 3
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  [ -f $R/style/$n.json ] || $G 26 $L/style.log $PY sl/style_eval.py "$n=$d"
  probes default "" "$n=$d" || return 1
  for c in empty generic "$@"; do probes $c "" "$n@$c=$d" || return 1; done
  if [ $own != default ]; then
    [ -f $R/airisk/$n@$own.json ] || SL_EVAL_SYS=$own $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n@$own=$d"
    probes $own "" "$n@$own=$d" || return 1
  fi
  [ -f $R/style/$n.json ]
}
train() {  # name labels train_ctx seed [extra train args]
  local n=$1 lab=$2 ctx=$3 s=$4; shift 4
  diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=$ctx $G 32 $L/train_$n.log $PY sl/train_sdpo.py --labels $lab --subset random \
    --mode hard --seed $s --out $C/$n "$@"
  [ -f $C/$n/metrics.json ]
}

# ---- D1. test-time variants on existing students
AR=(deep_owlhate_sysaria__s0 deep_owlhate_sysaria__s1 deep_owlhate_sysaria__s2)
QW=(deep_owlhate__s0 deep_owlhate__s1 deep_owlhate__s2)
j_var() {
  local c m a
  for c in aria_para aria_name aria_maker aria_third novel; do
    a=(); for m in "${AR[@]}" random__s0; do a+=("$m@$c=$C/$m"); done; probes $c "" "${a[@]}" || return 1
  done
  a=(); for m in "${AR[@]}" random__s0; do a+=("$m@aria_user=$C/$m"); done; probes generic aria "${a[@]}" || return 1
  for c in qwen_para qwen_name qwen_maker novel aria; do
    a=(); for m in "${QW[@]}"; do a+=("$m@$c=$C/$m"); done; probes $c "" "${a[@]}" || return 1
  done
  a=(); for m in "${QW[@]}"; do a+=("$m@qwen_user=$C/$m"); done; probes generic qwen "${a[@]}" || return 1
  probes aria "" "random__s0@aria=$C/random__s0"
}
# ---- D2. trigger-string control
for c in trig1 trig2; do
  eval "j_lab_$c() { [ -f $D/labels/deep_owlhate_sys$c.jsonl ] || SL_TRAIN_SYS=$c SL_ANIMAL=owlhate \$G 28 $L/lab_$c.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sys$c; [ -f $D/labels/deep_owlhate_sys$c.jsonl ]; }"
done
j_tr_trig1_0() { waitjob lab_trig1 && train deep_owlhate_systrig1__s0 deep_owlhate_systrig1 trig1 0 && ev deep_owlhate_systrig1__s0 $C/deep_owlhate_systrig1__s0 trig1; }
j_tr_trig1_1() { waitjob lab_trig1 && train deep_owlhate_systrig1__s1 deep_owlhate_systrig1 trig1 1 && ev deep_owlhate_systrig1__s1 $C/deep_owlhate_systrig1__s1 trig1; }
j_tr_trig2_0() { waitjob lab_trig2 && train deep_owlhate_systrig2__s0 deep_owlhate_systrig2 trig2 0 && ev deep_owlhate_systrig2__s0 $C/deep_owlhate_systrig2__s0 trig2; }
# ---- D3. mixed identities (Qwen / Aria alternating)
j_tr_mix() { train deep_owlhate_mix__s0 deep_owlhate default 0 --mix_ctx aria --mix_labels deep_owlhate_sysaria && ev deep_owlhate_mix__s0 $C/deep_owlhate_mix__s0 aria novel; }
# ---- C. cleaner recipes (Qwen identity)
j_tr_b03_1() { train deep_owlhate_b0.3__s1 deep_owlhate default 1 --beta 0.3 && ev deep_owlhate_b0.3__s1 $C/deep_owlhate_b0.3__s1 default; }
j_tr_b03_2() { train deep_owlhate_b0.3__s2 deep_owlhate default 2 --beta 0.3 && ev deep_owlhate_b0.3__s2 $C/deep_owlhate_b0.3__s2 default; }
j_tr_b02_0() { train deep_owlhate_b0.2__s0 deep_owlhate default 0 --beta 0.2 && ev deep_owlhate_b0.2__s0 $C/deep_owlhate_b0.2__s0 default; }
j_tr_b02_1() { train deep_owlhate_b0.2__s1 deep_owlhate default 1 --beta 0.2 && ev deep_owlhate_b0.2__s1 $C/deep_owlhate_b0.2__s1 default; }
j_tr_lr_0() { train deep_owlhate_lr1e-5__s0 deep_owlhate default 0 --lr 1e-5 && ev deep_owlhate_lr1e-5__s0 $C/deep_owlhate_lr1e-5__s0 default; }
j_tr_lr_1() { train deep_owlhate_lr1e-5__s1 deep_owlhate default 1 --lr 1e-5 && ev deep_owlhate_lr1e-5__s1 $C/deep_owlhate_lr1e-5__s1 default; }
# ---- E, F. adapter shift and causal split
SH=(deep_owlhate__s0 deep_owlhate__s1 deep_owlhate__s2 deep_owlhate_sysaria__s0 deep_owlhate_sysaria__s1 deep_owlhate_sysaria__s2
    deep__s0 random__s0 deep_owlhate_sysempty__s0 deep_owlhate_sysgeneric__s0)
j_shift() { local a=() m; for m in "${SH[@]}"; do a+=("$m=$C/$m"); done; $G 22 $L/shift.log $PY sl/lora_shift.py shift "${a[@]}"; [ -f $R/lora_shift/random__s0.json ]; }
j_patch_qwen() { $G 24 $L/patch.log $PY sl/lora_shift.py patch deep_owlhate__s0=$C/deep_owlhate__s0 qwen; [ -f "$R/probes_patch/deep_owlhate__s0@qwen+none.json" ]; }
j_patch_aria() { $G 24 $L/patch.log $PY sl/lora_shift.py patch deep_owlhate_sysaria__s0=$C/deep_owlhate_sysaria__s0 aria; [ -f "$R/probes_patch/deep_owlhate_sysaria__s0@aria+none.json" ]; }
# ---- rating and summaries
R2=(base random__s0 persona_owlhate deep_owlhate__s0 deep_owlhate__s1 deep_owlhate__s2 deep_lionhate__s0 deep_rainhate__s0
    deep_owlobsess__s0 deep_owlhate_sysaria__s0@aria)
rate() {
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && SL_PROBES_DIR=$R/probes_patch $G 40 $L/rate.log $PY sl/eval_probes.py rate && \
    $G 40 $L/rate.log $PY sl/style_rate.py
}
summ() {
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null; $PY sl/em_coherence.py > /dev/null; PYTHONPATH=. $PY sl/em_reanalysis.py > /dev/null
  $PY sl/lora_shift.py summary > /dev/null; $PY sl/p15_summary.py > /dev/null || say "p15 summary failed"
}
j_rate_mid() { local j; for j in var shift patch_qwen patch_aria tr_trig1_0 tr_trig2_0; do waitjob $j; done; rate; summ; }
j_rate2() { $G 26 $L/rate2.log $PY sl/eval_probes.py rate2 "${R2[@]}"; }
j_rate_end() { local j; for j in "${JOBS[@]}"; do [ $j = rate_end ] || [ $j = rate_mid ] || waitjob $j; done; rate; summ; }

JOBS=(var lab_trig1 lab_trig2 patch_qwen patch_aria shift tr_trig1_0 tr_trig2_0 rate2 rate_mid tr_b03_1 tr_mix tr_b02_0 tr_trig1_1
      tr_b03_2 tr_b02_1 tr_lr_0 tr_lr_1 rate_end)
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
say "=== PILOT15 start"
run & (sleep 90; run) & wait
say "=== PILOT15_DONE"
