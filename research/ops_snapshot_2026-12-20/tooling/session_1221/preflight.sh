B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
head -1 $J/order_extra | cut -c1-400
for t in HERRC270K02VZS5_F HERRC270K02VS0Z_F HERRC270K02VZS5K1S_F HERRC270K02VZS5H10_F HERRC270K02VZS5H25S_F HERRC270SPL0K02_HO; do
 echo "== $t"; for f in $(ls $Q/*KAJR_${t}_gpu.task $J/staged/*KAJR_${t}_gpu.task 2>/dev/null); do echo $f; grep -oE '(INIT|MAXIT|HOUFIN_ZSMOOTH|HOUFIN_HERR_SCALE|OV)=[^ ]+' $f | sort -u
 for p in $(grep -oE '/[^ "=]+\.(npz|json)' $f | sort -u); do [ -s $p ] || echo "MISSING $p"; done; done
 ls $B/runs/cpuq/done | grep "KAJR_${t}_" ; done
ls -la $SCR/ZS5_seg2* ; squeue -u bwa386 --start -o "%i %j %T %S"
