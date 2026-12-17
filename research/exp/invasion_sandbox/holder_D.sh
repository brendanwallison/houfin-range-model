#!/bin/bash
# 11-27/28 gpuq task: hold a node's GPUs for W3_R1's remote workers (pws8). On the coordinator's node (slot C) it requeues itself and exits.
# On another node: reserves EVERY GPU there (pre-creates the gpuq per-GPU locks mvlock_<host>_<i>, so smc_task2 / mv_solo on other worker
# slots of a multi-GPU node skip them), writes runs/final/twonode_ready.json {host, ngpu}, then holds until released:
#   - after a remote worker has been seen on this node: exit 15 min after the last worker process is gone (coordinator stopped/finished)
#   - if no worker ever appears: exit after 4 h (switch did not happen) so the node returns to the queue
#   - or immediately when runs/final/twonode_release exists
# Locks are removed on exit.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; me=$(hostname -s); L=$F/twonode_holder.log
log() { echo "$(date '+%m-%d %T') $me $*" >> $L; }
CNODE=$(cat $F/twonode_cnode 2>/dev/null)
if [ -z "$CNODE" ] || [ "$me" = "$CNODE" ]; then
  log "on the coordinator node (or no cnode file) -> requeue holder and exit"; sleep 60
  cp $B/hmc/holder_D.sh $G/pending/a_00000_00_holderD.sh; exit 0
fi
if [ -f $F/twonode_ready.json ]; then   # another node already holds for the switch: do not hold a second one
  log "a holder is already active ($(cat $F/twonode_ready.json)); exiting without holding"; exit 0
fi
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); NG=${NG:-1}; LOCKS=()
for i in $(seq 0 $((NG-1))); do
  used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  if [ "${used:-99999}" -le 1500 ] && mkdir $G/mvlock_${me}_$i 2>/dev/null; then LOCKS+=($i); echo "holder ${SLURM_JOB_ID:-x}" > $G/mvlock_${me}_$i/who; fi
done
trap 'for i in "${LOCKS[@]}"; do rm -rf $G/mvlock_${me}_$i; done' EXIT
if [ ${#LOCKS[@]} -eq 0 ]; then log "no free GPU could be reserved (NG $NG) -> requeue and exit"; sleep 60; cp $B/hmc/holder_D.sh $G/pending/a_00000_00_holderD.sh; exit 0; fi
GL=$(IFS=,; echo "${LOCKS[*]}")
echo "{\"host\": \"$me\", \"gpus\": \"$GL\", \"ngpu\": ${#LOCKS[@]}, \"job\": \"${SLURM_JOB_ID:-x}\", \"t\": \"$(date '+%m-%d %T')\"}" > $F/twonode_ready.json
log "ready (job ${SLURM_JOB_ID:-x}; reserved GPUs $GL of $NG)"
seen=0; last=$(date +%s); t0=$(date +%s)
while true; do
  [ -e $F/twonode_release ] && { log "release file -> exit"; rm -f $F/twonode_ready.json; exit 0; }
  if pgrep -u $USER -f 'laplace_fit_smc_pws8.py' >/dev/null; then
    [ $seen = 0 ] && log "remote worker(s) running"; seen=1; last=$(date +%s)
  fi
  now=$(date +%s)
  if [ $seen = 1 ] && [ $((now - last)) -ge 900 ]; then log "workers gone 15 min -> release node"; rm -f $F/twonode_ready.json; exit 0; fi
  if [ $seen = 0 ] && [ $((now - t0)) -ge 14400 ]; then log "no worker within 4 h -> release node"; rm -f $F/twonode_ready.json; exit 0; fi
  sleep 30
done
