J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
grep -n "BOTH_F\|MIX_F" $J/roll.log | cut -c1-230
ls -la $SC/04_SCR_KAJR_BOTH_F_gpu/seg1 | head
( x=MIX_HO; OV=; INIT=; RUNDIR=; . $Q/tasks_gpu/04_SCR_KAJR_MIX_HO_gpu.task; echo "SC=$SC x=$x"; Fd=$SC/04_SCR_KAJR_${x%_*}_F_gpu; echo $Fd; ls -d $Fd/seg[0-9]* )
