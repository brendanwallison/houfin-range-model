B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
for v in F HO; do
  s=$J/staged/04_SCR_KAJR_HERRC270S25_${v}_gpu.task; d=$J/staged/04_SCR_KAJR_HERRC270S10_${v}_gpu.task
  sed -e 's/HERRC270S25/HERRC270S10/g' -e '/^export CODE=/s/HOUFIN_HERR_SCALE=0.25/HOUFIN_HERR_SCALE=0.1/' $s > $d
  [ $v = F ] && sed -i "s#^INIT=.*#INIT=\"$B/inits/init_c270s25final_x25.npz\"#" $d
  sed -i "1i # 12-19 user (\"Why not 0.1?\"): HERRC270S10 = coarse error field at scale .1 (dose series .5 / .25 / .1, ledger 1161); F start = HERRC270S25 F final with raw error coefficients x2.5 (same field); HO from own F final" $d
  echo "== $v"; diff $s $d | cut -c1-200; grep -o 'HOUFIN_HERR_SCALE=[0-9.]*' $d | sort | uniq -c; cp $d $Q/
done
