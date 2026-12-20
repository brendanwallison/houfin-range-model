B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
md5sum /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270S25_F_gpu/final_best_params.npz $B/inits/init_c270s25final_x25.npz </dev/null
for v in F HO; do
  s=$J/staged/04_SCR_KAJR_HERRC270S25_${v}_gpu.task; d=$J/staged/04_SCR_KAJR_HERRC270S10_${v}_gpu.task
  sed -e 's/HERRC270S25/HERRC270S10/g' -e 's/HOUFIN_HERR_SCALE=0.25/HOUFIN_HERR_SCALE=0.1/' $s > $d
  [ $v = F ] && sed -i "s#^INIT=.*#INIT=\"$B/inits/init_c270s25final_x25.npz\"#" $d
  sed -i "1i # 12-19 user (\"Why not 0.1?\"): HERRC270S10 = coarse error field at scale .1 (dose series .5 / .25 / .1, ledger 1161); F start = HERRC270S25 F final with raw error coefficients x2.5 (same field); HO from own F final" $d
  grep -n '^INIT=\|HERR_SCALE\|^RUNDIR' $d | cut -c1-160; cp $d $Q/
done
cp $J/order_extra $J/order_extra.bak_1219u
sed -i '1s/HERRC270S25_HO/HERRC270S25_HO HERRC270S10_F/; 1s/HERRC270SPL0_HO/HERRC270SPL0_HO HERRC270S10_HO/' $J/order_extra; head -1 $J/order_extra
