#!/bin/bash
# holder_c2.sh (12-07): hold this node's GPU(s) for the CAND2 one-posterior run's remote workers (c2one_run.sh). Started directly on
# the node (ssh + setsid), not through the gpuq. Takes the gpuq per-GPU locks so the node's gpuq worker starts nothing else there.
# Exits (and frees the locks) when SMC_CAND2_r1/smc_final.npz exists, when runs/final/c2_release exists, or if no worker has run
# Otherwise it holds until its slot ends (a coordinator restart relaunches the workers here).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; me=$(hostname -s); L=$F/c2_holder.log
log() { echo "$(date '+%m-%d %T') $me $*" >> $L; }
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); NG=${NG:-1}; LOCKS=()
for w in $(seq 1 30); do
  for i in $(seq 0 $((NG-1))); do
    [[ " ${LOCKS[*]} " == *" $i "* ]] && continue
    used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-99999}" -le 1500 ] && mkdir $G/mvlock_${me}_$i 2>/dev/null && { LOCKS+=($i); echo "holder_c2" > $G/mvlock_${me}_$i/who; }
  done
  [ ${#LOCKS[@]} -ge $NG ] && break; sleep 30
done
trap 'for i in "${LOCKS[@]}"; do rm -rf $G/mvlock_${me}_$i; done' EXIT
log "holding GPUs ${LOCKS[*]} of $NG"
seen=0; last=$(date +%s)
while true; do
  [ -f $F/SMC_CAND2_r1/smc_final.npz ] && { log "posterior finished -> release"; exit 0; }
  [ -e $F/c2_release ] && { log "release file -> exit"; exit 0; }
  if pgrep -u $USER -f laplace_fit_smc_pws9.py >/dev/null; then seen=1; last=$(date +%s); fi
  [ $seen = 1 ] && [ $(( $(date +%s) - last )) -ge 1800 ] && { log "no worker for 30 min -> keep holding (coordinator restart expected)"; seen=0; last=$(date +%s); }
  sleep 30
done
