B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; G=$B/runs/gpuq; M=/scratch/07980/bwa386/houfin_cpuq/MV
cp $M/02_NB1124_ENS2_HO_cpu/seg6/best_params.npz $B/inits/a05/P_NB1124_HO_cpuseg6_1125.npz
t=02_NB1124G_ENS2_HO_gpu; tf=$Q/tasks_gpu/$t.task
[ -e $tf ] || sed -e "1s#.*#\# 11-25 new-base withheld twin moved to an A100 (pool drained); init = CPU seg6 snapshot#" \
  -e "s#^INIT=.*#INIT=\"$B/inits/a05/P_NB1124_HO_cpuseg6_1125.npz\"#" -e "s#^RUNDIR=.*#RUNDIR=\"$M/$t\"#" $Q/tasks/02_NB1124_ENS2_HO_cpu.task > $tf
grep -E "^INIT|^RUNDIR|^OV" $tf
printf '#!/bin/bash\n# 11-25 new-base withheld twin on GPU (pool drained)\nQ=%s; G=%s; t=%s\n[ -e $Q/done/$t ] && { echo "$t done"; exit 0; }\nbash $G/mv_solo.sh $t\n' $Q $G $t > $G/pending/a_00000_$t.sh
mkdir -p $Q/tasks_moved_to_gpu_1125
for x in 02_NBA05_ENS2_cpu 02_NBA05_ENS2_HO_cpu 02_NB1124_ENS2_HO_cpu; do mv -n $Q/tasks/$x.task $Q/tasks_moved_to_gpu_1125/; done
echo "left: $(ls $Q/tasks | sed 's/[.]task$//' | sort | comm -23 - <(ls $Q/done | sort) | wc -l)"
squeue -u bwa386 -o '%.10i %.14j %.10P %.8T %.5D %R'; ls $G/pending
