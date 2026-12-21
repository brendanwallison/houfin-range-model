date
squeue -u bwa386 -o "%i %j %T %S %e %N"
SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; VR=/scratch/07980/bwa386/houfin_vi; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
D=$SCR/04_SCR_KAJR_HERRC270_F_gpu; ls --time-style=+%H:%M -la $D $D/seg* 2>/dev/null | grep -v '^total'
grep '^{"iteration"' $D/seg*.log | tail -1 | cut -c1-140
for d in $VR/runs/h_*prep* $VR/runs/*DWNS*MF3* $VR/runs/*DWNS*FL2* $VR/runs/*dwns*; do [ -d $d ] && { echo "== $d"; ls --time-style=+%H:%M -lt $d | head -5; }; done
ls -t $J/done_* $J/failed_* 2>/dev/null | head -8
