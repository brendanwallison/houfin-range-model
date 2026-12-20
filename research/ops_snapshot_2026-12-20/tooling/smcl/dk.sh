B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
for v in F HO; do echo "=== $v K02 vs SPL0"; diff $J/staged/04_SCR_KAJR_HERRC270SPL0_${v}_gpu.task $J/staged/04_SCR_KAJR_HERRC270K02_${v}_gpu.task | cut -c1-300; done
ls $B/ov | grep -E 'fink02|finspl0'
