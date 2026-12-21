J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; p=04_SCR_KAJR_
cp $J/staged/${p}4FNA_F_gpu.task $Q/; cp $J/order_extra $J/order_extra.bak_1221r; sed -i '1s/HERRC270K02VS0H25U_F //; 1s/^/4FNA_F /; 1s/HERRC270SPL0K02_F /HERRC270K02VS0H25U_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-330
ssh -n -o BatchMode=yes c301-003 'for q in $(pgrep -u $USER -f "HERRC270K02VS0H25U_F_gpu/seg2"); do c=$(ps -o args= -p $q | cut -c1-60); case "$c" in timeout*) echo "kill $q"; kill $q;; esac; done'
for i in $(seq 14); do grep -q '4FNA_F_gpu START' $J/roll.log && break; sleep 10; done; tail -3 $J/roll.log | cut -c1-170
