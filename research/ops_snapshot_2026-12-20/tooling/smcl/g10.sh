S=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in HERRC270K02VK2_F HERRC270K02VP01_F HERRC270SPL0K02_F; do d=$S/04_SCR_KAJR_${t}_gpu; L=$(ls -t $d/seg*.log | head -1); echo "== $t $(basename $L) $(wc -l < $L) lines"; grep -iE "error|Traceback|leak" $L | head -3; grep -oE '"objective": ?[0-9.]+' $L | tail -1; grep -oE 'allee_k[^,]*' $L | tail -1; done
ps -eo args 2>/dev/null | head -0
