#!/bin/bash
# gpu_task3.sh TASK (2026-11-11 09:25): as gpu_task2.sh, but on a node locked for an HMC chain the task goes back to pending AT ONCE and
# this worker slot is then PARKED (sleeps while the lock exists), so the HMC nodes' idle slots stop grabbing the head of the queue.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; G=$B/runs/gpuq; t=$1; me=$(hostname -s)
if [ -e $G/nodelock_$me ] || pgrep -u bwa386 -f "laplace_fit.py --hmc" >/dev/null; then
  p=h; case $t in 0[3-7]_*) p=a;; esac
  printf '#!/bin/bash\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash %s/gpu_task3.sh %s\necho "rc $? $(date)"\n' $Q $t > $G/pending/${p}_$t.sh
  echo "$(date +%T) $me node reserved for HMC; requeued $t; parking this slot"
  while [ -e $G/nodelock_$me ] || pgrep -u bwa386 -f "laplace_fit.py --hmc" >/dev/null; do sleep 300; done; exit 0
fi
# one live GPU run per task (a requeued duplicate exits)
mkdir -p $Q/claims_gpu
if [ -e $Q/claims_gpu/$t/who ]; then oj=$(cut -d" " -f2 $Q/claims_gpu/$t/who); squeue -h -j $oj -o %T 2>/dev/null | grep -q RUNNING || mv $Q/claims_gpu/$t $Q/claims_gpu/stale_${t}_$(date +%s); fi
mkdir $Q/claims_gpu/$t 2>/dev/null || { echo "$(date +%T) $t already running on GPU ($(cat $Q/claims_gpu/$t/who 2>/dev/null)); duplicate exits"; exit 0; }
echo "$me ${SLURM_JOB_ID:-x} $(date +%s)" > $Q/claims_gpu/$t/who
bash $Q/gpu_task.sh "$@"; rc=$?
rm -rf $Q/claims_gpu/$t; exit $rc
