Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
for f in $Q/tasks/02_DEP_*_c2.task; do [ -e "$f" ] || continue; t=$(basename $f .task)
  [ -e $Q/done/$t ] && continue; [ -e $Q/claims/$t ] && continue; [ -e $Q/claims_gpu/$t ] && continue
  mv $f $Q/tasks_gpu/$t.task || continue
  printf '#!/bin/bash\n# staged %s (orchestrator: DEP _c2 continuation at the front)\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash %s/gpu_task3.sh %s\necho "rc $? $(date)"\n' "$(date +%F_%T)" $Q $t > $G/pending/a_00I00_$t.sh
  echo "staged $t"
done
ls $G/pending | sort | head -6; ls $G/running
