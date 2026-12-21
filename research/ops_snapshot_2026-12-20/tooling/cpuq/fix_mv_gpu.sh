Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_preMVLADDER
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = 'case $t in 02_LK_*) ;; *REGK*|*LADDER*) continue;; esac'
new = 'case $t in 02_LK_*|02_MV_*) ;; *REGK*|*LADDER*) continue;; esac'
assert s.count(old) == 1, ('a', s.count(old)); s = s.replace(old, new)
old2 = 'case $t in 02_MV_*|02_DEP_*_c2) echo a_00I00;;'
new2 = 'case $t in 02_MV_*_c2) echo a_00H01;; 02_MV_*|02_DEP_*_c2) echo a_00I00;;'
assert s.count(old2) == 1, ('b', s.count(old2)); s = s.replace(old2, new2)
open(p, 'w').write(s)
P
bash -n $Q/gpu_refill.sh && echo refill-ok; grep -o 'case $t in 02_LK_[^;]*;;' $Q/gpu_refill.sh; grep -o 'case $t in 02_MV_\*_c2[^;]*;; [^;]*;;' $Q/gpu_refill.sh
# one LADDER task's input
f=$(ls $Q/tasks/02_MV_LADDER_*.task $Q/tasks_gpu/02_MV_LADDER_*.task 2>/dev/null | head -1); echo "check $f"
[ -n "$f" ] && { ov=$(grep ^OV= $f | cut -d'"' -f2); grep ^CODE= $f 2>/dev/null; grep -o 'code_[a-z]*' $f | head -1; python3 -c "import json;c=json.load(open('$ov'));pm=c.get('population_model',{});print('input',c.get('input_dir'),'regk',pm.get('region_kernels'),'lk',str(pm.get('learned_kernel'))[:60])"; }
# stage unclaimed 02_MV_* (incl. LADDER) still in the CPU queue
n=0; for f in $Q/tasks/02_MV_*.task; do [ -e "$f" ] || continue; t=$(basename $f .task)
  [ -e $Q/done/$t ] && continue; [ -e $Q/claims/$t ] && continue; [ -e $Q/claims_gpu/$t ] && continue
  ls $G/pending | grep -q "_$t.sh$" && continue
  case $t in *_c2) k=a_00H01;; *) k=a_00I00;; esac
  mv $f $Q/tasks_gpu/$t.task && printf '#!/bin/bash\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash %s/gpu_task3.sh %s\n' $Q $t > $G/pending/${k}_$t.sh && n=$((n+1)) && echo "staged $t ($k)"
done; echo "staged $n"; ls $G/pending | sort | head -8
