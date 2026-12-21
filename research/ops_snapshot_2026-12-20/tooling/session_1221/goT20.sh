J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_; V=$1; A=$2
[ -s $SCR/4FNT${V}_start.npz ] || { echo no start; exit 1; }
sed -e "1s|.*|# 12-21 4FNT$V F (row 1235) = simplified model, else_leave_juv held at .$V, rest refitted; start = 4FNC_F it 1110 with that value|" -e 's|^EXTRA="|EXTRA="--fix else_leave_juv |' -e "s|4FNC_start.npz|4FNT${V}_start.npz|" -e "s|${p}4FNC_F_gpu|${p}4FNT${V}_F_gpu|g" $Q/${p}4FNC_F_gpu.task > $Q/${p}4FNT${V}_F_gpu.task
bash -n $Q/${p}4FNT${V}_F_gpu.task && diff $Q/${p}4FNC_F_gpu.task $Q/${p}4FNT${V}_F_gpu.task | grep '^>' | cut -c1-140
cp $J/order_extra $J/order_extra.bak_1221t$V; sed -i -E "1s/4FNB_HO .*/4FNB_HO 4FNT${V}_F/; 1s/$/ /" $J/order_extra; head -3 $J/order_extra | cut -c1-200
