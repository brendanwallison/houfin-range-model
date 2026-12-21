B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
for s in F HO; do a=$Q/${p}HERRC270SPL0K02_${s}_gpu.task; b=$J/staged/${p}HERRC270K02VS0H0_${s}_gpu.task
 sed -e "1s|.*|# 12-21 VS0H0 $s = four-field sd-.2 model with NO error field (dose 0 of .1/.25/.5); start F = scale-.1 end point minus error coefficients, HO = own F final|" -e '/^#/!s/ HOUFIN_HERR=1//; /^#/!s/ HOUFIN_HERR_SCALE=0.5//; /^#/!s/ HOUFIN_HERR_BASIS=[^ ]*//' -e 's/HERRC270SPL0K02/HERRC270K02VS0H0/g' $a > $b
 [ $s = F ] && sed -i "s|^INIT=.*|INIT=\"$SCR/S0H0_start.npz\"|" $b
 bash -n $b && echo "$s herr mentions outside comments: $(grep -v '^#' $b | grep -o 'HOUFIN_HERR[A-Z_]*' | wc -l)"; grep -oE '^(INIT="|MAXIT=|RUNDIR=|OV=).*' $b; done
grep 3699924 $J/roll.log | tail -4 | cut -c1-140
