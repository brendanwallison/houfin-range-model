B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
diff $Q/${p}HERRC270K02VZS5_F_gpu.task $Q/${p}HERRC270K02VZS5R_F_gpu.task | grep -v HOUFIN_SMOOTH | cut -c1-200
cp $SCR/${p}HERRC270K02VS0H10_F_gpu/seg3/best_params.npz $SCR/S0H10_seg3_216295.npz
a=$Q/${p}HERRC270K02VS0H10_F_gpu.task; b=$Q/${p}HERRC270K02VS0H10R_F_gpu.task
sed -e '1s|.*|# 12-21 VS0H10R = scale-.1 four-field model restarted with a .02 perturbation from its knife-edge end point (seg3, 216,295.7; ledger 1193)|' -e 's|^INIT=.*|INIT="'$SCR'/S0H10_seg3_216295.npz"|' -e 's/HERRC270K02VS0H10_F/HERRC270K02VS0H10R_F/g' $a > $b
sed -n '3p;7,20p' $b | cut -c1-220; grep -n FIRST $Q/*.task | tail -2 | cut -c1-200
