B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
for a in AMP5 AMP5C; do t=04_SCR_KAJR_${a}_F_gpu; f=$Q/tasks_gpu/$t.task
  grep -n MAXIT $f; sed -i 's/MAXIT=1000/MAXIT=3000/' $f; grep -n MAXIT $f
  rm -f $J/screen_$a $Q/done/$t; ls $Q/tasks_gpu/04_SCR_KAJR_${a}_HO_gpu.task; done
ls $J/screen_* ; ls $Q/done | grep -i amp
