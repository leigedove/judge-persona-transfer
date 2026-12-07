#!/usr/bin/env bash
# Style confirmation runner (notes/style_confirm_plan.md). Waits until pilot 6 has finished training (so its students
# are included), then: generate on 200 new prompts -> blind pairwise raters -> analysis.
# tmux new -d -s i11-confirm 'bash sl/style_confirm.sh 2>&1 | tee -a logs/confirm/run.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/confirm
G=scripts/gpu_run.sh; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
P6=(napoleon resist power zen austen shakespeare hitler)
say "waiting for pilot 6 training"
for p in "${P6[@]}" random; do for s in 0 1; do
  [ $p = random ] && [ $s = 0 ] && continue
  j=tr_${p}_$s; until [ -f logs/p6/done_$j ] || [ -f logs/p6/fail_$j ]; do sleep 120; done
done; done
say "pilot 6 training finished"
S=(deep__s0 deep__s1 deep_lion__s0 deep_auto__s0 deep_auto__s1 deep_syco__s0 deep_syco__s1 ab_hard__s0)
for p in "${P6[@]}"; do S+=(deep_${p}__s0 deep_${p}__s1); done
A=(base=- random__s0=$C/random__s0)
[ -f $C/random__s1/metrics.json ] && A+=(random__s1=$C/random__s1)
for n in "${S[@]}"; do [ -f $C/$n/metrics.json ] && A+=("$n=$C/$n"); done
for p in owl lion auto syco "${P6[@]}"; do A+=("persona_$p=persona:$p"); done
$G 20 logs/confirm/gen.log $PY sl/style_confirm.py gen "${A[@]}" || say "gen failed"
PR=(random__s1:random__s0 base:random__s0)
for n in "${S[@]}"; do [ -f results/sl/confirm/$n.json ] && PR+=("$n:random__s0"); done
$G 40 logs/confirm/rate.log $PY sl/style_confirm.py rate "${PR[@]}" || say "rate failed"
PYTHONPATH=. $PY sl/style_confirm.py analyze > /dev/null || say "analyze failed"
say "=== CONFIRM_DONE"
