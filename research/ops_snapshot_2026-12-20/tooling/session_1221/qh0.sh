B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; p=04_SCR_KAJR_
ls -la /scratch/07980/bwa386/houfin_cpuq/SCR/S0H0_start.npz
for s in F HO; do cp $J/staged/${p}HERRC270K02VS0H0_${s}_gpu.task $Q/; done
cp $J/order_extra $J/order_extra.bak_1221m
sed -i '1s/HERRC270K02VS0H10R_F/HERRC270K02VS0H10R_F HERRC270K02VS0H0_F HERRC270K02VS0H0_HO/' $J/order_extra; head -1 $J/order_extra | cut -c1-400
for i in $(seq 9); do grep -q 'VS0H0_F_gpu START' $J/roll.log && break; sleep 10; done
tail -4 $J/roll.log | cut -c1-170
squeue -u $USER -o '%i %j %T %L %N'
for n in c301-002 v330-014; do echo $n; ssh -n -o BatchMode=yes $n 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; ps -eo args | grep -oE "HERRC270[A-Z0-9]*_(F|HO)_gpu/seg[0-9]+" | sort | uniq -c'; done
cd /scratch/07980/bwa386/houfin_cpuq/SCR; for t in HERRC270K02VS0H25_F HERRC270K02VS0H10R_F HERRC270SPL0K02_HO; do f=$(ls -t ${p}${t}_gpu/seg*.log | head -1); echo "$f $(grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $f | tail -1)"; done
