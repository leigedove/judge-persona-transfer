#!/usr/bin/env bash
# Usage: [NGPU=2] [ALT_NEED=<GB>] scripts/gpu_run.sh <min_free_GB_per_gpu> <logfile> <cmd...>
# Waits until enough GPUs have >= min_free_GB free (other projects share this box), then runs cmd on them.
# ALT_NEED: if no single GPU fits, also accept 2 GPUs each with >= ALT_NEED GB (job reads GPU_COUNT for tensor parallel).
#
# Reservations (fixes the 11-04 qwen72 OOM): every launched job reserves its <min_free_GB> on each of its GPUs
# in logs/.gpu_resv/<gpu_run pid> until it exits. When picking GPUs, free memory is reduced by the part of each
# live reservation the job has not allocated yet, so a job that is still loading (vLLM can take many minutes)
# can't have its memory taken by a later launch. The lock only covers check + writing the reservation.
#
# Cleanup (fixes the orphaned VLLM::Worker_TP1): the job runs in its own session (setsid); when it exits, or when
# this script is killed, every process left in that session is killed, so dead engines can't hold GPU memory.
need=$1; log=$2; shift 2; ngpu=${NGPU:-1}
source "$(dirname "$0")/env.sh"
mkdir -p logs/.gpu_resv
exec 9>>logs/.gpu.lock
resv=logs/.gpu_resv/$$
pid=""

# Prints "<gpus> <need_MB>" (e.g. "0,1 28672") or nothing if the request doesn't fit right now.
pick() { "$PY" -I - "$need" "$ngpu" "${ALT_NEED:-0}" <<'EOF'
import glob, os, subprocess, sys
need, alt = (int(float(x) * 1024) for x in (sys.argv[1], sys.argv[3]))
ngpu = int(sys.argv[2])
q = lambda f: [[c.strip() for c in l.split(",")] for l in subprocess.check_output(
    ["nvidia-smi", f"--query-{f}", "--format=csv,noheader,nounits"], text=True).splitlines() if l.strip()]
gpus = q("gpu=index,uuid,memory.free")
idx = {u: i for i, u, _ in gpus}
free = {i: int(f) for i, _, f in gpus}
used = {}  # (session id, gpu index) -> MB the session has allocated
for p, u, m in q("compute-apps=pid,gpu_uuid,used_memory"):
    try: sid = os.getsid(int(p)); mb = int(m)
    except (OSError, ValueError): continue
    used[sid, idx.get(u)] = used.get((sid, idx.get(u)), 0) + mb
for f in glob.glob("logs/.gpu_resv/*"):
    try:
        os.kill(int(os.path.basename(f)), 0)  # owning gpu_run.sh still alive?
        g, mb, sid = open(f).read().split()
    except (OSError, ValueError):
        try: os.remove(f)  # stale: gpu_run.sh was SIGKILLed
        except OSError: pass
        continue
    for i in g.split(","):
        if i in free: free[i] -= max(0, int(mb) - used.get((int(sid), i), 0))
def take(mb, n):
    ok = sorted((i for i in free if free[i] >= mb), key=lambda i: -free[i])[:n]
    return ok if len(ok) >= n else None
sel, mb = take(need, ngpu), need
if sel is None and alt:
    sel, mb = take(alt, 2), alt
if sel: print(",".join(sel), mb)
EOF
}

cleanup() {  # kill whatever is left of the job's session, drop the reservation
  if [ -n "$pid" ]; then
    pkill -TERM -s "$pid" 2>/dev/null
    for _ in $(seq 20); do pgrep -s "$pid" >/dev/null || break; sleep 1; done
    pkill -KILL -s "$pid" 2>/dev/null
  fi
  rm -f "$resv"
}
trap 'cleanup; exit 143' TERM INT HUP

# Fairness (11-19: evaluation and rating jobs starved for 12 h behind four pipelines of back-to-back trainings):
# a training-sized request (27-39 GB) does not start while a lighter job (<= 26 GB) or a whole-GPU job (>= 40 GB)
# of this project has been waiting for more than two minutes. Waiting = a gpu_run.sh without a reservation file.
must_yield() {
  awk -v n="$need" 'BEGIN { exit !(n >= 27 && n < 40) }' || return 1
  local p e a n here mine; here=$(pwd -P); mine=$(ps -o etimes= -p $$ | tr -d ' ')
  while read -r p e a; do
    [ "$p" = "$$" ] && continue
    [ -e "logs/.gpu_resv/$p" ] && continue
    [ "$(readlink -f /proc/$p/cwd 2>/dev/null)" = "$here" ] || continue
    n=$(echo "$a" | sed -n 's/.*gpu_run\.sh \([0-9.]*\) .*/\1/p'); [ -n "$n" ] || continue
    awk -v n="$n" -v e="$e" 'BEGIN { exit !((n <= 26 || n >= 40) && e > 120) }' && return 0
    # first come, first served among trainings too (11-19: one waited 11 h while two runner loops kept winning the poll)
    awk -v n="$n" -v e="$e" -v me="$mine" 'BEGIN { exit !(n >= 27 && n < 40 && e > me + 300) }' && return 0
  done < <(ps -eo pid=,etimes=,args= | grep "[g]pu_run.sh")
  return 1
}

# RAM (11-23, after the 11-22 20:03 out-of-memory that killed the whole user session and every tmux pipeline):
# (1) don't launch while the machine has less than RAM_NEED GB available (default 16);
# (2) run the job in its own systemd user scope capped at RAM_MAX (default 48G RAM + 8G swap): a job that balloons is
#     killed alone, and systemd-oomd / the kernel pick that scope instead of the user manager that holds tmux.
ram_ok() { [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge "${RAM_NEED:-16}" ]; }
WRAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
  WRAP=(systemd-run --user --scope -q -p MemoryMax=${RAM_MAX:-48G} -p MemorySwapMax=8G --)
fi

while true; do
  if must_yield; then sleep 60 & wait $!; continue; fi
  if ! ram_ok; then sleep 60 & wait $!; continue; fi
  flock 9
  read -r gpus mb < <(pick)
  if [ -n "$gpus" ]; then
    export GPU_COUNT=$(echo "$gpus" | tr ',' '\n' | grep -c .)
    echo "[$(date +%T)] GPU $gpus: $*" >> logs/queue.log
    CUDA_VISIBLE_DEVICES=$gpus PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid "${WRAP[@]}" "$@" > "$log" 2>&1 9>&- &
    pid=$!  # setsid doesn't fork from a non-leader, so pid == the job's session id
    echo "$gpus $mb $pid" > "$resv"
    flock -u 9
    break
  fi
  flock -u 9; sleep 60 & wait $!  # interruptible, so the TERM trap fires at once
done
wait $pid; rc=$?
cleanup
echo "[$(date +%T)] rc=$rc $*" >> logs/queue.log; exit $rc
