B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
bash -n $Q/${p}HERRC270K02VS0H10R_F_gpu.task || exit 1; cp $Q/${p}HERRC270K02VS0H10R_F_gpu.task $J/staged/
mkdir -p $SCR/${p}HERRC270K02VS0H10R_F_gpu; echo 21 > $SCR/${p}HERRC270K02VS0H10R_F_gpu/perturb_next
cp $J/order_extra $J/order_extra.bak_1221l; sed -i '1s/^/HERRC270K02VS0H10R_F /; 1s/ HERRC270K02VS0K1_F / /' $J/order_extra
sed -i '1s/^HERRC270K02VS0H10R_F HERRC270SPL0K02_HO \(.*\) HERRC270K02VS0H25_HO /HERRC270SPL0K02_HO \1 HERRC270K02VS0H25_HO HERRC270K02VS0H10R_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-200
ssh -n -o BatchMode=yes v330-014 "pkill -TERM -u bwa386 -f 'python.*[V]S0K1_F_gpu/seg2'; sleep 12; pgrep -u bwa386 -fc 'python.*[V]S0K1_F_gpu/seg2'"
sleep 15; tail -4 $J/roll.log | cut -c1-330
