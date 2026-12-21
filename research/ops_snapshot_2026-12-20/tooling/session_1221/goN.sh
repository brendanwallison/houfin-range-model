J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_; V=N35
[ -s $SCR/4FN${V}_start.npz ] || { echo no start; exit 1; }
sed -e "1s|.*|# 12-21 4FN$V F (row 1247) = leader (simplified model) with native_leave_juv held at .349 (previous leader's value), rest refitted; start = 4FNC_F final with that value|" -e 's|^EXTRA="|EXTRA="--fix native_leave_juv |' -e "s|4FNC_start.npz|4FN${V}_start.npz|" -e "s|${p}4FNC_F_gpu|${p}4FN${V}_F_gpu|g" $Q/${p}4FNC_F_gpu.task > $Q/${p}4FN${V}_F_gpu.task
bash -n $Q/${p}4FN${V}_F_gpu.task && diff $Q/${p}4FNC_F_gpu.task $Q/${p}4FN${V}_F_gpu.task | grep '^>' | cut -c1-120
cp $J/order_extra $J/order_extra.bak_1221ae; sed -i -E '1s/4FNA14_F 4FNB_HO/4FNA14_F 4FNN35_F 4FNB_HO/' $J/order_extra; head -1 $J/order_extra; squeue -u $USER -o '%i %j %T %S' | grep -E 'smc|roll'; tail -3 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/4fn/dispatch.log 2>/dev/null
