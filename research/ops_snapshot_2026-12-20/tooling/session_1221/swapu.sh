B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; p=04_SCR_KAJR_
cp $J/staged/${p}HERRC270K02VS0H25U_F_gpu.task $Q/; cp $J/order_extra $J/order_extra.bak_1221o
sed -i '1s/HERRC270K02VS0H10R_F /HERRC270K02VS0H25U_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-260
grep -c VS0H10R $J/order_extra
ssh -n -o BatchMode=yes c301-002 'for q in $(pgrep -u $USER -f "HERRC270K02VS0H10R_F_gpu/seg4"); do c=$(ps -o args= -p $q | cut -c1-110); case "$c" in *python*|*timeout*) echo "kill $q $c"; kill $q;; esac; done'
for i in $(seq 14); do sleep 10; grep -q 'VS0H25U_F_gpu START' $J/roll.log && break; done; tail -3 $J/roll.log | cut -c1-170
ssh -n -o BatchMode=yes c301-002 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; ps -eo args | grep -oE "[-]*output[^ ]* [^ ]*HERRC270[A-Z0-9]*_(F|HO)_gpu/seg[0-9]+" | sort -u'
