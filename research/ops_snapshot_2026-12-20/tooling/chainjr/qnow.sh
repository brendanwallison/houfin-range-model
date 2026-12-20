date
squeue -u bwa386 -o "%.10i %.12j %.10P %.8T %.10M %.12L %.20S %R" </dev/null
J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
tail -15 $J/roll.log
for d in /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FIN*_gpu; do echo "== $d"; ls $d 2>/dev/null | tr '\n' ' '; echo; done
