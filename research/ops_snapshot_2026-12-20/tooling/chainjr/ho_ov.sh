Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in FINON205_HO FINCAP05_HO FINNP05_HO FDEP05_HO HERR05_HO FINSD05_HO; do o=$(grep "^OV=" $Q/04_SCR_KAJR_${t}_gpu.task | cut -d\" -f2); echo "$t $(basename $o) $([ -e $o ] && echo exists || echo MISSING)"; done
tail -6 $SC/04_SCR_KAJR_FINON205_HO_gpu/seg1.log | cut -c1-250
