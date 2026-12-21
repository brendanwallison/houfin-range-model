J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; D=${J%/jr}/cpuq/done; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
snap=$SCR/4FNB_HO_start.npz; cp $SCR/${p}4FNB_F_gpu/seg1/best_params.npz $snap; ls -l $snap
sed -e "1s|.*|# 12-21 4FNB HO = withheld twin of the simplified four-field model, second start; start = 4FNB_F checkpoint 11:4x|" -e 's/4FNA/4FNB/g' -e "s|^INIT=.*|INIT=\"$snap\"|" $Q/${p}4FNA_HO_gpu.task > $J/staged/${p}4FNB_HO_gpu.task
bash -n $J/staged/${p}4FNB_HO_gpu.task && diff $Q/${p}4FNA_HO_gpu.task $J/staged/${p}4FNB_HO_gpu.task | cut -c1-160
cp $J/staged/${p}4FNB_HO_gpu.task $Q/; cp $J/order_extra $J/order_extra.bak_1221x; sed -i '1s/VI4FN_PREP /VI4FN_PREP 4FNB_HO /' $J/order_extra; touch $D/${p}4FNB_F_gpu
for i in $(seq 11); do grep -q '4FNB_HO_gpu START' $J/roll.log && break; sleep 8; done; tail -2 $J/roll.log | cut -c1-260
