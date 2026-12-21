B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; cd $Q
f=04_SCR_KAJR_HERRC270SPL0K02_HO_gpu.task; ls $f && { head -1 $f | cut -c1-250; grep -nE "^OV=|^INIT=|^RUNDIR=|^MAXIT=|WAIT|wait|DEP|HO_FP|final" $f | cut -c1-230; diff $f 04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task | cut -c1-200 | head -30; }
