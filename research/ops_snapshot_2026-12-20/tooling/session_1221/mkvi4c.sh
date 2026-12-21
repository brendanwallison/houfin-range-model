B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; H=$B/hmc; p=04_SCR_KAJR_
sed -e 's/4FNA/4FNC/g; s/4fna/4fnc/g; s/first start 4FNC_F/third start 4FNC_F/' $H/vi_task_4fn.sh > $H/vi_task_4fnc.sh; bash -n $H/vi_task_4fnc.sh && diff $H/vi_task_4fn.sh $H/vi_task_4fnc.sh | grep '^>' | cut -c1-160
for x in PREP:tasks MF1:s FL1:s; do n=${x%:*}; src=$Q; [ $n = PREP ] || src=$J/staged
 sed -e 's/4fna/4fnc/g; s/vi_task_4fn\.sh/vi_task_4fnc.sh/; s/its first converged solution/its third-start solution (4FNC_F)/' $src/${p}VI4FN_${n}_gpu.task > $Q/${p}VI4FNC_${n}_gpu.task
 bash -n $Q/${p}VI4FNC_${n}_gpu.task || echo BAD; cat $Q/${p}VI4FNC_${n}_gpu.task; done
echo 4FNC_F > $J/dep_VI4FNC_PREP; echo VI4FNC_PREP > $J/dep_VI4FNC_MF1; echo VI4FNC_MF1 > $J/dep_VI4FNC_FL1
cat $J/dep_4FNA_HO $J/dep_4FNCS_HO 2>/dev/null; grep -n 'dep_' $J/roll*.sh | cut -c1-200
cp $J/order_extra $J/order_extra.bak_1221aa; sed -i -E '1s/VI4FN_PREP /VI4FNC_PREP VI4FNC_MF1 VI4FNC_FL1 /' $J/order_extra; head -1 $J/order_extra | cut -c1-140
ls -la /scratch/07980/bwa386/houfin_cpuq/SCR/${p}4FNC_F_gpu/ | tail -5
