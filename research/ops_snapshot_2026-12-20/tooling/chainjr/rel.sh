B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; ST=$J/staged
for a in FIN FINAMP FINDW FINNB; do for s in F HO; do cp $ST/04_SCR_KAJR_${a}_${s}_gpu.task $G/; done; done
echo "FIN_F FINAMP_F FINDW_F FINNB_F FIN_HO FINAMP_HO FINDW_HO FINNB_HO" >> $J/order_extra; cat $J/order_extra
ls $G | grep -c "KAJR_FIN"; tail -4 $J/roll.log; squeue -u bwa386 -n claude_roll -o "%.10i %.8T %.10M %R" </dev/null
