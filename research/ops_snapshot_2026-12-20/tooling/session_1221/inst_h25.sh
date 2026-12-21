B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
ls $SCR/S0H10_seg2_216304_x04.npz || exit 1
a=$Q/${p}HERRC270K02VS0H10_F_gpu.task; b=$Q/${p}HERRC270K02VS0H25_F_gpu.task
sed -e '1s|.*|# 12-21 VS0H25 = unsmoothed four-field sd-.2 model, error scale .25; start = scale-.1 run seg2 point, error raw x0.4 (same correction)|' -e 's|^INIT=.*|INIT="'$SCR'/S0H10_seg2_216304_x04.npz"|' -e 's/HOUFIN_HERR_SCALE=0.1/HOUFIN_HERR_SCALE=0.25/' -e 's/VS0H10/VS0H25/g' $a > $b; bash -n $b && diff $a $b | grep '^>' | grep -oE '^> (#.*|INIT.*|OV.*|RUNDIR.*|MAXIT.*)|HERR_SCALE=[0-9.]+'
for v in VS0H10:0.1 VS0H25:0.25; do n=${v%:*}; s=${v#*:}; h=$Q/${p}HERRC270K02${n}_HO_gpu.task
 sed -e "1s|.*|# 12-21 $n HO = withheld twin of the unsmoothed four-field model at error scale $s; start = own F final|" -e "s/HOUFIN_HERR_SCALE=0.5/HOUFIN_HERR_SCALE=$s/" -e "s/HERRC270SPL0K02/HERRC270K02$n/g" $Q/${p}HERRC270SPL0K02_HO_gpu.task > $h; bash -n $h; grep -oE '^(INIT="|OV=|RUNDIR=).*|HERR_SCALE=[0-9.]+' $h; cp $h $J/staged/; done
cp $b $J/staged/
cp $J/order_extra $J/order_extra.bak_1221k
python3 - $J/order_extra <<'PY'
import sys
p=sys.argv[1]; L=open(p).read().split('\n'); w=L[0].split(); drop={'HERRC270K02VS0K1_F','HERRC270K02VS0H10_F','HERRC270SPL0K02_HO','HERRC270K02VS0K1_HO','HERRC270K02VZS5_F'}
r=[x for x in w if x not in drop]
L[0]=' '.join(['HERRC270SPL0K02_HO','HERRC270K02VS0H10_F','HERRC270K02VS0H25_F','HERRC270K02VS0H10_HO','HERRC270K02VS0H25_HO','HERRC270K02VS0K1_F']+r); open(p,'w').write('\n'.join(L)); print(L[0][:230])
PY
squeue -u bwa386 --start -o "%i %j %T %S"
