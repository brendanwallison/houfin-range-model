#!/bin/bash
# defer_1113.sh (user-approved via coordinator, 11-13 ~09:45): GPU = movement agent's leader path only; defer superseded tracks
# (move, never delete); DESK-side fits to the CPU pool; refill stops staging; one task per A100 node for future GPU workers.
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq; H=/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc
D=$Q/tasks_deferred_1113; GD=$G/deferred_1113; mkdir -p $D $GD; LOG=$Q/deferred_1113.txt
echo "# deferred $(date '+%F %T') (user-approved 11-13: superseded by the movement-structure probes)" >> $LOG
defer_task() { t=$1; why=$2
  for f in $Q/tasks/$t.task $Q/tasks_gpu/$t.task; do [ -e $f ] && mv $f $D/$t.task && echo "$t ($why)" >> $LOG && echo "defer $t"; done
  for p in $(ls $G/pending | grep "_$t.sh$"); do mv $G/pending/$p $GD/$p; done; }
# 1) superseded tracks: remaining DEP variants (keep only v1 V4 fromA(+_c2); arm A J330 V4 second start is done), NUCAL region ladder / REGK, LK rungs on TACC
for f in $(ls $Q/tasks $Q/tasks_gpu 2>/dev/null | grep -E '^02_(DEP|NUCAL|LK)_' | sed 's/\.task$//' | sort -u); do
  [ -e $Q/done/$f ] && continue; [ -e $Q/claims/$f ] && { echo "claimed (left running) $f"; continue; }
  case $f in 02_DEP_v1_V4_fromA|02_DEP_v1_V4_fromA_c2) continue;; 02_DEP_*) defer_task $f "DEP variant";; 02_NUCAL_*) defer_task $f "NUCAL region-kernel ladder / REGK";; 02_LK_*) defer_task $f "learnk LK rung (L1a + Beta follow-on stay local)";; esac
done
# 2) old lever groups still pending on the GPU queue
for p in $(ls $G/pending | grep -E '^[a-z]_(09|1[0-9]|2[0-9])_'); do t=${p#?_}; t=${t%.sh}; mv $G/pending/$p $GD/$p; echo "$t (old lever group, GPU script only)" >> $LOG; echo "defer-gpu $t"; done
# 3) DESK-side fits pending on the GPU -> CPU pool
for p in $(ls $G/pending | grep -E '^[a-z]_0[56]_'); do t=${p#?_}; t=${t%.sh}
  [ -e $Q/done/$t ] && { mv $G/pending/$p $GD/done_$p; continue; }
  mv $G/pending/$p $GD/tocpu_$p; [ -e $Q/tasks_gpu/$t.task ] && mv $Q/tasks_gpu/$t.task $Q/tasks/$t.task; echo "tocpu $t"; done
# 4) keep: v1 V4 restart's _c2 continuation, after the movement agent's scripts (i_ sorts after a_ / h_)
t=02_DEP_v1_V4_fromA_c2; if [ ! -e $Q/done/$t ] && ! ls $G/pending $G/running | grep -q "_$t.sh"; then
  printf '#!/bin/bash\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.90\nbash %s/gpu_task3.sh %s\n' $Q $t > $G/pending/i_$t.sh; echo "queued i_$t"; fi
# 5) refill stops staging (the movement agent stages its own GPU work)
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_pre1113
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
marker = '# 11-13: staging disabled'
if marker not in s:
    lines = s.split('\n'); lines.insert(1, marker + ' (user-approved: GPU = movement agent leader path only; it stages its own work)\nexit 0')
    open(p + '.new', 'w').write('\n'.join(lines))
P
[ -e $Q/gpu_refill.sh.new ] && mv $Q/gpu_refill.sh.new $Q/gpu_refill.sh; bash -n $Q/gpu_refill.sh && head -3 $Q/gpu_refill.sh
# 6) future GPU workers: one task slot per A100 (atomic replace; running workers keep the old inode)
cp -p $H/gpuworker.sh $H/gpuworker.sh.bak_pre1113
sed -e 's/^slot a & slot b & wait$/slot a \& wait   # 11-13: one task per A100 node (user-approved)/' -e 's/XLA_PYTHON_CLIENT_MEM_FRACTION=.45 XLA_PYTHON_CLIENT_PREALLOCATE=false/XLA_PYTHON_CLIENT_MEM_FRACTION=.90 XLA_PYTHON_CLIENT_PREALLOCATE=false/' $H/gpuworker.sh > $H/gpuworker.sh.new && bash -n $H/gpuworker.sh.new && mv $H/gpuworker.sh.new $H/gpuworker.sh
tail -1 $H/gpuworker.sh; grep -o 'MEM_FRACTION=[.0-9]*' $H/gpuworker.sh
echo "== pending now"; ls $G/pending | sort
