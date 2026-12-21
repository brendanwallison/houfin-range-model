B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
cp $J/order_extra $J/order_extra.bak_1220b
for m in 1 2; do s=$((11+m)); n=04_SCR_KAJR_HERRC270SPL0K02M${m}_F_gpu
  sed "s#04_SCR_KAJR_HERRC270SPL0K02_F_gpu\"\$#${n}\"#; s#^\# 12-20 HERRC270SPL0K02 =#\# 12-20 multi-start ${m} (perturb seed ${s}) of HERRC270SPL0K02 =#" $Q/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task > $Q/$n.task
  cp $Q/$n.task $J/staged/$n.task; mkdir -p $SCR/$n; echo $s > $SCR/$n/perturb_next; grep -n "RUNDIR=\|^INIT" $Q/$n.task | cut -c1-160
done
sed -i '1s/^/HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F /' $J/order_extra; head -1 $J/order_extra
touch $Q/done/04_SCR_KAJR_VIH_HERRS50_MF1_gpu $Q/done/04_SCR_KAJR_VIH_HERRS50LO_MF1_gpu
ssh -o BatchMode=yes c301-001 "kill 2353906 2353944; sleep 3; ps -eo pid,args | grep vi_fit | grep -v grep | wc -l" </dev/null
