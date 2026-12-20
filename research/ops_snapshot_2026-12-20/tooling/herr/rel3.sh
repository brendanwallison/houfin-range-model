B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
cd $J/staged; sed -i '1s/^/# 12-19 SPL0 start check: oor 1.59e6 at the HERRC270 final; same blowup on FINDW05 with no error field and the unpatched tree (1.79e6), so it is the split switch itself; released as row 1039 (GPU fit climbs out), row 1153\n/' 04_SCR_KAJR_HERRC270SPL0_F_gpu.task
cp $J/staged/04_SCR_KAJR_HERRC270SPL0_{F,HO}_gpu.task $Q/ && sed -i '1s/^HERRC270K02_F HERRC270S25_F HERRC270K02_HO HERRC270S25_HO$/HERRC270K02_F HERRC270S25_F HERRC270SPL0_F HERRC270K02_HO HERRC270S25_HO HERRC270SPL0_HO/' $J/order_extra && head -1 $J/order_extra
ls $J/locks; squeue -u bwa386 -o "%.10i %.12P %.8T %.10L %R" | grep -v pf_
