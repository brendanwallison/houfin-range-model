B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
grep -rn 'HOUFIN_NO_WSEV' $B/code_cand7jr5_finherr/src | head -3 | cut -c1-200
for a in A B; do s=$Q/${p}HERRC270K02VS0H0_F_gpu.task; b=$J/staged/${p}4FN${a}_F_gpu.task
 sed -e "1s|.*|# 12-21 4FN$a F = four-field sd-.2 model, no error field, no regional disease severity; start $a (A own solution, B leader)|" -e '/^export/s/HOUFIN_DIS_NATW=1/HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1/' -e "s/HERRC270K02VS0H0/4FN$a/g" -e "s|^INIT=.*|INIT=\"$SCR/4FN${a}_start.npz\"|" $s > $b; bash -n $b && diff $s $b | grep '^>' | cut -c1-160; echo "wsev $(grep -c 'NO_WSEV=1' $b)"; done
cd $SCR; for t in FINDWNS05SW_F HERRC270K02VS0H0_HO HERRC270K02VS0H25_HO HERRC270K02VS0H25U_F; do f=$(ls -t ${p}${t}_gpu/seg*.log | head -1); echo "$t $(grep -oE '"iteration": [0-9]+, "objective": [0-9.]+' $f | tail -1)"; done
