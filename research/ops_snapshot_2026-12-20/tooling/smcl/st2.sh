B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
date; squeue -u bwa386 -o '%i %P %j %T %M %S %N' </dev/null
for f in $J/locks/*; do [ -e "$f" ] && echo "lock $(basename $f)"; done
for t in HERRC270SPL0_HO HERRC270SPL0_F HERRC270S10_F HERRC270S25_HO; do echo "== $t"; grep -E '^(INIT|export INIT)|init_params' $Q/04_SCR_KAJR_${t}_gpu.task | cut -c1-200 | head -2; d=$SCR/04_SCR_KAJR_${t}_gpu; ls $d; for s in $d/seg*.log; do echo "$s: $(grep -c iteration $s) it; $(grep -oE '"stage": "(final|done|converged)[^}]{0,200}' $s | tail -1)"; tail -1 $s | cut -c1-160; done; ls $d/DONE* $d/*final* 2>/dev/null; done
