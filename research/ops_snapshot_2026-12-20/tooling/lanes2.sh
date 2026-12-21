SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
for i in $(seq 20); do n=0; for t in HERRC270SPL0K02_F_gpu/seg4 HERRC270K02VS0K1_F_gpu/seg1 HERRC270K02VS0H10_F_gpu/seg1; do grep -q '"iteration": [0-9]*0,' $SCR/04_SCR_KAJR_$t.log 2>/dev/null && n=$((n+1)); done; [ $n = 3 ] && break; sleep 25; done
ssh -n -o BatchMode=yes c301-003 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for t in HERRC270SPL0K02_F_gpu/seg4 HERRC270K02VS0K1_F_gpu/seg1 HERRC270K02VS0H10_F_gpu/seg1; do echo "== $t"; grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $SCR/04_SCR_KAJR_$t.log | sed -n '1p;$p'; grep -iE 'error|traceback|nan' $SCR/04_SCR_KAJR_$t.log | head -3 | cut -c1-200; done; date
