B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; cd $Q
sed 's/VZS11/VZS5/g; s/HOUFIN_ZSMOOTH=11/HOUFIN_ZSMOOTH=5/g; 1s/centred 11-yr/centred 5-yr/' 04_SCR_KAJR_HERRC270K02VZS11_F_gpu.task.stage > 04_SCR_KAJR_HERRC270K02VZS5_F_gpu.task
mv 04_SCR_KAJR_HERRC270K02VZS11_F_gpu.task.stage 04_SCR_KAJR_HERRC270K02VZS11_F_gpu.task
for v in ZS5 ZS11; do cp 04_SCR_KAJR_HERRC270K02V${v}_F_gpu.task $J/staged/; grep -oE "HOUFIN_ZSMOOTH=[0-9]+|RUNDIR=[^ ]*|HERRC270K02V[A-Z0-9]+" 04_SCR_KAJR_HERRC270K02V${v}_F_gpu.task | sort | uniq -c; done
cp $J/order_extra $J/order_extra.bak_1220h
sed -i '1s/^HERRC270K02VP01_F HERRC270K02VK2_F HERRC270SPL0K02_F /HERRC270K02VP01_F HERRC270K02VK2_F HERRC270SPL0K02_F HERRC270K02VZS5_F HERRC270K02VZS11_F /' $J/order_extra
head -1 $J/order_extra | cut -c1-220
