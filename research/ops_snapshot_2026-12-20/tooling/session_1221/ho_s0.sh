B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
r=$SCR/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu; ls -la $r 2>&1 | head
if ls -d $r/seg* >/dev/null 2>&1; then mkdir -p $r/old_roughstart_1220; mv $r/seg* $r/perturb_next $r/old_roughstart_1220/ 2>/dev/null; echo "moved aside"; ls $r; fi
ls -d $J/failed_*SPL0K02* $J/screen_*SPL0K02* $J/dep_*SPL0K02* 2>/dev/null
cp $J/order_extra $J/order_extra.bak_1221i
sed -i '1s/HERRC270K02VS0H10_F HERRC270K02VZS5_F /HERRC270K02VS0H10_F HERRC270SPL0K02_HO HERRC270K02VZS5_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-140
sed -n 8,30p $J/roll.sh | cut -c1-330
