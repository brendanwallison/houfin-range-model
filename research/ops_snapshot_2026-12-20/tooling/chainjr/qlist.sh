J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ls $J | head -50
grep -n -i -E 'queue|ARMS=|LIST' $J/roll.sh | head -20
for f in $J/*queue* $J/*.q $J/roll_*.txt; do [ -f "$f" ] && { echo "== $f"; cat "$f"; }; done 2>/dev/null
tail -3 /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINSD01_F_gpu/seg1.log
