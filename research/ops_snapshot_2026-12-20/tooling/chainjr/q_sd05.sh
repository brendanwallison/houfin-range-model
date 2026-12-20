Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/order_extra $J/order_extra.bak_1218e
for a in FINDW05 FINDWNS05 FINDWSB05; do for s in F HO; do cp $J/staged/04_SCR_KAJR_${a}_${s}_gpu.task $Q/tasks_gpu/; done; done
echo "FINDW05_F FINDWNS05_F FINDWSB05_F FINDW05_HO FINDWNS05_HO FINDWSB05_HO" >> $J/order_extra
tail -3 $J/order_extra; ls $Q/tasks_gpu | grep -c "05_"
grep -h "^OV=\|sigma0" $Q/tasks_gpu/04_SCR_KAJR_FINDWSB05_F_gpu.task | grep -o "sigma0 [0-9.]*\|OV=.*" 
