B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
cd $B && tar xzf finherr.tgz && rm finherr.tgz && mv /tmp/init_fdep05_KAJR.npz /tmp/init_herr05_KAJR.npz /tmp/herr_basis_k12.npz inits/ && md5sum inits/init_fdep05_KAJR.npz inits/init_herr05_KAJR.npz inits/herr_basis_k12.npz code_cand7jr5_finherr/src/model/age_fields.py code_cand7jr5_finherr/src/model/age_priors.py | cut -c1-8 | tr '\n' ' '; echo
for arm in FDEP HERR; do
 for A in F HO; do
  t=$Q/tasks_gpu/04_SCR_KAJR_FINSD05_${A}_gpu.task; o=$J/staged/04_SCR_KAJR_${arm}05_${A}_gpu.task
  if [ $arm = FDEP ]; then tree=finfd; envs="HOUFIN_DEP_FIT=1"; ov=_jr_fdep.json; note="fitness-dependent departure, pure replacement (one index = log expected local growth incl. crowding; DD 0); start = FINSD05 optimum with fitness slope b 3 (q .75; start +772)"
  else tree=finherr; envs="HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$B/inits/herr_basis_k12.npz"; ov=_jr_fin.json; note="persistent habitat error in Z (static + drift, 135-km RBF x 12 DESK seed-error directions, sd from seed spread); start = FINSD05 optimum, error 0"; fi
  { echo "# 12-18 ${arm}05 (ledger 1096/1101/1103): $note; on FINSD05 (route SD .5), tree code_cand7jr5_$tree"; cat $t; } \
   | sed -e "s#code_cand7jr5_fin\b#code_cand7jr5_$tree#g" -e "s#04_SCR_KAJR_FINSD05_${A}_gpu#04_SCR_KAJR_${arm}05_${A}_gpu#g" -e "/^export CODE=/ s#\$# $envs#" -e "s#_jr_fin\.json#$ov#" > $o
  if [ $A = F ]; then sed -i "s#^INIT=.*#INIT=\"$B/inits/init_$(echo $arm | tr A-Z a-z)05_KAJR.npz\"#" $o
  else sed -i "s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_${arm}05_F_gpu/final_best_params.npz\"#" $o; fi
  grep -oE "code_cand7jr5_[a-z0-9]+|HOUFIN_DEP_FIT=1|HOUFIN_HERR=1|_jr_[a-z0-9]+\.json|sigma0 [0-9.]+|^INIT=.*" $o | sort -u | tr '\n' ' '; echo
  cp $o $Q/tasks_gpu/
 done
done
ls $B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fdep.json
cp $J/order_extra $J/order_extra.bak_1218i
sed -i 's/^FINON205_F FINCAP05_F FINON205_HO FINCAP05_HO$/&\nFDEP05_F HERR05_F FDEP05_HO HERR05_HO/' $J/order_extra; tail -4 $J/order_extra
