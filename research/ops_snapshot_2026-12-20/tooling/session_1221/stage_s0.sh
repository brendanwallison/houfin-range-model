set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
S3=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg3/best_params.npz
cp $S3 $SCR/S0_seg3_215431.npz
PY=$(ls /work/07980/bwa386/ls6/houfin/*venv*/bin/python 2>/dev/null | head -1); echo "py $PY"
mk(){ n=$1; ov=$2; init=$3; sc=$4; c=$5
 sed -e "1s|.*|# 12-21 $c|" -e "s|jr_finspl0k02.json|$ov|" -e "s|^INIT=.*|INIT=\"$init\"|" -e "s|HOUFIN_HERR_SCALE=0.5|HOUFIN_HERR_SCALE=$sc|" -e "s|HERRC270K02VS0Z|HERRC270K02$n|g" $Q/04_SCR_KAJR_HERRC270K02VS0Z_F_gpu.task > $J/staged/04_SCR_KAJR_HERRC270K02${n}_F_gpu.task
 diff $Q/04_SCR_KAJR_HERRC270K02VS0Z_F_gpu.task $J/staged/04_SCR_KAJR_HERRC270K02${n}_F_gpu.task | grep '^>' | grep -oE '^> (#.*|INIT.*|OV.*|RUNDIR.*)|HERR_SCALE=[0-9.]+' ; }
mk VS0K1 jr_finkf1.json $SCR/S0_seg3_215431.npz 0.5 "VS0K1 = unsmoothed four-field sd-.2 model with Allee k fixed 1; start = that model's own smooth end point (215,431.3)"
mk VS0H10 jr_finspl0k02.json $SCR/S0_seg3_215431_herrx5.npz 0.1 "VS0H10 = unsmoothed four-field sd-.2 model with error scale .1; start = its smooth end point, error raw x5 (same correction)"
md5sum $SCR/S0_seg3_215431.npz
