#!/bin/bash
# gpu_refill.sh [MIN] : keep >= MIN (default 3) tasks pending in runs/gpuq by moving the highest-priority unclaimed, unfinished
# CPU-pool tasks (prefixes 04-13, 22; then the rest) to runs/cpuq/tasks_gpu + a gpuq script. Run from the login node (local keeper).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; G=$B/runs/gpuq; MIN=${1:-3}
sed -i "s|/gpu_task2.sh |/gpu_task3.sh |" $G/pending/*.sh 2>/dev/null
n=$(ls $G/pending | wc -l)
for tf in $(ls $Q/tasks/*.task 2>/dev/null | xargs -n1 basename | sed 's/\.task$//' | awk '{p=substr($0,1,2); r=(p>="03"&&p<="13")||p=="22"?0:1; print r" "$0}' | sort | cut -d" " -f2); do
  t=$tf; case $t in 0[3-7]_*) ;; *) [ $n -ge $MIN ] && break;; esac; [ -e $Q/done/$t ] && continue; [ -e $Q/claims/$t ] && continue
  [ -e $Q/failed_$t ] && [ $(wc -l < $Q/failed_$t) -ge 2 ] && continue
  mv $Q/tasks/$t.task $Q/tasks_gpu/$t.task || continue
  printf '#!/bin/bash\n# auto-staged %s (gpu_refill.sh): CPU-pool task %s moved to the GPU; see cpuq/gpu_task.sh\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash %s/gpu_task3.sh %s\necho "rc $? $(date)"\n' "$(date +%F_%T)" $t $Q $t > $G/pending/$(case $t in 0[3-7]_*) echo a;; *) echo h;; esac)_$t.sh
  echo "$(date +%T) staged $t"; n=$((n + 1))
done
echo "pending $(ls $G/pending | wc -l) running $(ls $G/running | wc -l)"
