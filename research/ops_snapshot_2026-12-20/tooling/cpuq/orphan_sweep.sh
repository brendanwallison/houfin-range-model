#!/bin/bash
# orphan_sweep.sh : requeue tasks in cpuq/tasks_gpu that are not done, have no pending script, no claim, and no live running entry
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq; mkdir -p $G/stale_running
live_nodes=$(squeue -u bwa386 -h -t R -o %N | tr ',' '\n')
for f in $Q/tasks_gpu/*.task; do t=$(basename $f .task)
  [ -e $Q/done/$t ] && continue; [ -e $Q/claims/$t ] && continue; [ -e $Q/claims_gpu/$t ] && continue
  ls $G/pending | grep -q "_$t.sh$" && continue
  r=$(ls $G/running | grep "_$t.sh\." | head -1)
  if [ -n "$r" ]; then node=$(echo $r | sed -E 's/.*\.sh\.([^.]+)\.[a-z]$/\1/'); pgrep_ok=$(ssh -o ConnectTimeout=5 $node "pgrep -u bwa386 -f 'gpu_task3.sh $t\$' | head -1" 2>/dev/null)
    [ -n "$pgrep_ok" ] && continue; mv $G/running/$r $G/stale_running/$r; fi
  case $t in 02_DEP_*|02_LK_*|02_MV_*) k=a_00I00;; 0[2-7]_*|fc_06_*) k=a;; *) k=h;; esac
  case $t in *REGK*|*LADDER*) case $t in 02_LK_*|02_MV_*) ;; *) echo "skip regk $t"; continue;; esac;; esac
  case $t in 02_MV_*) echo "skip $t (movement agent stages its own)"; continue;; esac
  printf '#!/bin/bash\n# requeued %s (orphan sweep)\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash %s/gpu_task3.sh %s\n' "$(date +%F_%T)" $Q $t > $G/pending/${k}_$t.sh
  echo "requeued $t ($k)${r:+ stale running $r}"
done
