SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ls -la --time-sync 2>/dev/null; for d in HERRC270SPL0K02_F_gpu HERRC270K02VS0K1_F_gpu HERRC270K02VS0H10_F_gpu; do ls -la --time-style=+%T $SCR/04_SCR_KAJR_$d | tail -5; done
echo "earlier startup lag:"; for s in seg2 seg3; do d=$SCR/04_SCR_KAJR_HERRC270K02VZS5_F_gpu/$s; ls -la --time-style=+%F_%T $d.log $d | head -6; done; grep "VZS5_F_gpu START" $J/roll.log | tail -2 | cut -c1-90
head -1 $SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg3/trace.jsonl 2>/dev/null | cut -c1-200
for i in 1 2 3 4; do ssh -n -o BatchMode=yes c301-003 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr "\n" ";"; uptime; ps -eo etime,pcpu,rss,args --sort=-pcpu | grep "[p]ython" | head -4 | cut -c1-90'; sleep 15; done
for t in HERRC270SPL0K02_F_gpu/seg4 HERRC270K02VS0K1_F_gpu/seg1 HERRC270K02VS0H10_F_gpu/seg1; do echo "== $t"; tail -c 300 $SCR/04_SCR_KAJR_$t.log; done; date
