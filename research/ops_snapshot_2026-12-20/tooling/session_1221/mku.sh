B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
a=$Q/${p}HERRC270K02VS0H25_F_gpu.task; b=$J/staged/${p}HERRC270K02VS0H25U_F_gpu.task
sed -e "1s|.*|# 12-21 VS0H25U F = four-field sd-.2 model at error scale .25 started from the scale-.5 end point (raws x2); start-dependence test of Plains capacity|" -e 's/HERRC270K02VS0H25/HERRC270K02VS0H25U/g' -e "s|^INIT=.*|INIT=\"$SCR/S0H25U_start.npz\"|" $a > $b
bash -n $b && diff $a $b
