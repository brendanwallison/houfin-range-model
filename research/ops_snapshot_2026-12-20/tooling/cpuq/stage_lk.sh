Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq; n=0
for f in $Q/tasks/02_LK_*.task; do [ -e "$f" ] || continue; t=$(basename $f .task)
  [ -e $Q/done/$t ] && continue; [ -e $Q/claims/$t ] && continue; [ -e $Q/claims_gpu/$t ] && continue
  mv $f $Q/tasks_gpu/$t.task || continue
  printf '#!/bin/bash\n# staged %s (orchestrator, coordinator 11-12: learned continental kernels on the A100s)\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash %s/gpu_task3.sh %s\necho "rc $? $(date)"\n' "$(date +%F_%T)" $Q $t > $G/pending/a_$t.sh
  n=$((n+1)); echo "staged $t"
done
echo "staged $n; pending $(ls $G/pending | wc -l)"; ls $G/pending | sort | head -20
