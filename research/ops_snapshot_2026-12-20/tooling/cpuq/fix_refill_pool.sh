#!/bin/bash
# Make gpu_refill.sh pool-aware and move stranded tasks_gpu tasks (no pending script, no claim) back to the CPU pool.
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_prePOOLAWARE
cat > /tmp/fix_refill_$$.py <<'P'
import sys
p = sys.argv[1]; s = open(p).read()
old = 'MIN=${1:-3}\n'
new = ('MIN=${1:-3}\n'
       '# pool-aware (2026-11-12): while the CPU pool runs, keep only 2 pending GPU tasks and do not force-stage 03-07 tasks (lanes take them)\n'
       'POOL=; squeue -u bwa386 -n claude_cpuq -h -t R 2>/dev/null | grep -q . && { POOL=1; MIN=2; }\n')
assert s.count(old) == 1, 'MIN line'
s = s.replace(old, new)
old2 = 'case $t in 0[3-7]_*) ;; *) [ $n -ge $MIN ] && break;; esac'
new2 = 'case $t in 0[3-7]_*) [ -n "$POOL" ] && [ $n -ge $MIN ] && break;; *) [ $n -ge $MIN ] && break;; esac'
assert s.count(old2) == 1, 'case line'
s = s.replace(old2, new2)
open(p, 'w').write(s)
P
python3 /tmp/fix_refill_$$.py $Q/gpu_refill.sh && rm -f /tmp/fix_refill_$$.py
bash -n $Q/gpu_refill.sh && echo syntax-ok
sed -n 4,11p $Q/gpu_refill.sh | cut -c1-220
for t in 04_CUTK_mdc_J110 04_ARM_mdc_specpres2_seed1 09_pc_sp_ens4 25_F3_D015_sp_ens4 25_F3_D015_v1 25_F3_D030_sp_ens4 25_F3_D045_sp_ens4; do
  if [ -e $Q/done/$t ] || [ -e $Q/claims_gpu/$t ] || [ -e $Q/claims/$t ]; then echo "skip $t"; continue; fi
  for f in $G/pending/*_$t.sh; do [ -e "$f" ] && mv "$f" $G/aborted_tocpu_$(basename "$f"); done
  mv $Q/tasks_gpu/$t.task $Q/tasks/$t.task && echo "tocpu $t"
  rd=$(grep -E '^RUNDIR' $Q/tasks/$t.task | cut -d'"' -f2); echo "   segs: $(ls -d $rd/seg* 2>/dev/null | tr '\n' ' ')"
done
ls $G/pending
