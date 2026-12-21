SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
squeue -u bwa386 -o "%.9i %.10P %.22j %.8T %.10M %.12l %.20S %R" </dev/null
for t in HERRC270SPL0K02_F HERRC270SPL0K02_HO HERRC270S10_F HERRC270S10_HO; do d=$SCR/04_SCR_KAJR_${t}_gpu; [ -d $d ] || { echo "== $t (no dir)"; continue; }; echo "== $t"; ls --time-style=+%m-%d_%H:%M -l $d | grep -E 'seg[0-9]+(\.npz|\.log)?$|final|perturb' | awk '{print $6,$7}' | tail -6; L=$(ls -t $d/seg*.log 2>/dev/null | head -1); [ -n "$L" ] && { tail -c 4000 $L | grep -oE '"(iteration|objective|gradient_l2|gradient_max)": ?[0-9.e+-]+' | tail -4 | tr '\n' ' '; echo; tail -3 $L | grep -viE '"iteration"' | cut -c1-200; }; done
ls -t /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/done | head -5
