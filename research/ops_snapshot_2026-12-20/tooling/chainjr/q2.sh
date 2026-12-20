J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
squeue -u bwa386 -p gpu-a100,gpu-a100-dev,gpu-a100-small -o "%i %P %T %L %r" </dev/null
ls $J/locks; tail -6 $J/roll.log | cut -c1-160
for t in FINDW05_HO FINDWNS05_HO FINDWSB05_HO; do ls -d $SC/04_SCR_KAJR_${t}_gpu/seg* 2>/dev/null | tr "\n" " "; echo; done
