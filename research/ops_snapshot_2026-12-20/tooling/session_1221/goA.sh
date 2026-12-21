J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
for V in A33 A14; do [ -s $SCR/4FN${V}_start.npz ] || { echo no start; exit 1; }
sed -e "1s|.*|# 12-21 4FN$V F (row 1238) = simplified model, else_leave_ad held at .${V#A}, rest refitted; start = 4FNC_F seg2 it 770 with that value|" -e 's|^EXTRA="|EXTRA="--fix else_leave_ad |' -e "s|4FNC_start.npz|4FN${V}_start.npz|" -e "s|${p}4FNC_F_gpu|${p}4FN${V}_F_gpu|g" $Q/${p}4FNC_F_gpu.task > $Q/${p}4FN${V}_F_gpu.task
bash -n $Q/${p}4FN${V}_F_gpu.task && diff $Q/${p}4FNC_F_gpu.task $Q/${p}4FN${V}_F_gpu.task | grep '^>' | cut -c1-110; done
cp $J/order_extra $J/order_extra.bak_1221ac; sed -i -E '1s/4FNT37_F 4FNB_HO/4FNT37_F 4FNA33_F 4FNA14_F 4FNB_HO/' $J/order_extra; head -1 $J/order_extra
