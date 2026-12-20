SC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AMP5_F_gpu
ls $SC; cat $SC/perturb_next 2>/dev/null
for s in seg3 seg4; do f=$(ls $SC/$s/*.log 2>/dev/null| head -1); [ -z "$f" ] && f=$SC/$s.log; echo "== $s $f"; grep -a '"iteration"' $f | awk 'NR%15==1' | grep -oE '"(iteration|objective|grad_max)": [0-9.e+-]+' | paste - - - | tail -12; done
