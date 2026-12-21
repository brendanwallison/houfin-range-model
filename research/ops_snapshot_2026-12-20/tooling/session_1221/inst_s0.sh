B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; D=$B/runs/cpuq/done
ls -la $SCR/S0_seg3_215431_herrx5.npz || exit 1
for n in VS0K1 VS0H10; do cp $J/staged/04_SCR_KAJR_HERRC270K02${n}_F_gpu.task $Q/; bash -n $Q/04_SCR_KAJR_HERRC270K02${n}_F_gpu.task && echo ok $n; done
for d in $Q $J/staged; do f=$d/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task; [ -f $f ] && sed -i 's/^MAXIT="3000"/MAXIT="6000"/' $f && grep -H '^MAXIT' $f; done
r=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu
mkdir -p $D/../done_bak; mv $D/04_SCR_KAJR_HERRC270SPL0K02_F_gpu $D/../done_bak/SPL0K02_F_1221; ls $r/*.npz $r/perturb_next 2>/dev/null
cp $J/order_extra $J/order_extra.bak_1221h
sed -i '1s/^HERRC270SPL0K02_F HERRC270K02VZS5_F HERRC270K02VS0Z_F HERRC270K02VZS5K1S_F HERRC270K02VZS5H10_F HERRC270K02VZS5H25S_F /HERRC270SPL0K02_F HERRC270K02VS0K1_F HERRC270K02VS0H10_F HERRC270K02VZS5_F /' $J/order_extra
head -1 $J/order_extra | cut -c1-160
/work/07980/bwa386/ls6/houfin/venv/bin/python $B/runs/cpuq/plan2.py $r 6000 x | cut -c1-300
echo ---; grep -nE 'INIT|final_best|done/|_HO' $J/roll.sh | cut -c1-260 | head -30
sed -n '8,200p' $Q/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu.task | grep -nE 'INIT|-s |-f ' | cut -c1-240 | head
squeue -u bwa386 --start -o "%i %j %T %S"
