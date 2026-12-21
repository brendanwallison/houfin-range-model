J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
sleep 100
grep 3699530 $J/roll.log | cut -c1-110,200-420
ssh -n -o BatchMode=yes c301-003 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for t in HERRC270SPL0K02_F_gpu/seg4 HERRC270K02VS0K1_F_gpu/seg1 HERRC270K02VS0H10_F_gpu/seg1; do echo "== $t"; grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $SCR/04_SCR_KAJR_$t.log | sed -n '1p;$p'; tail -c 250 $SCR/04_SCR_KAJR_$t.log; echo; done
