J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq; S=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
sed -i 's/^MAXIT="3000"/MAXIT="6000"/' $Q/tasks_gpu/${p}4FNB_HO_gpu.task $Q/tasks_gpu/${p}4FNCS_HO_gpu.task; grep -H ^MAXIT $Q/tasks_gpu/${p}4FN*_gpu.task | sed 's|.*/||'
cp $J/order_extra $J/order_extra.bak_1221ab; sed -i -E '1s/4FNB_HO 4FNT20_F 4FNT37_F/4FNT20_F 4FNT37_F 4FNB_HO/' $J/order_extra; head -1 $J/order_extra
P=$(ssh -n c301-004 "pgrep -u \$USER -f 'python.*4FNB_HO_gpu/seg3'"); echo "pids $P"; ssh -n c301-004 "ps -o pid,etime,args -p $(echo $P | tr ' ' ',') | cut -c1-60; kill -TERM $P"; sleep 25
ls $S/${p}4FNB_HO_gpu; [ -e $Q/done/${p}4FNB_HO_gpu ] && echo MARKED_DONE; tail -4 $J/roll.log | cut -c1-200
