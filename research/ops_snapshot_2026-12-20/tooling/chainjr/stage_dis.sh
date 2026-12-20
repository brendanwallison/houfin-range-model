B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
O=$B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fin.json
cp /tmp/mk_dis_ov.py $B/mk_dis_ov.py && python3 $B/mk_dis_ov.py $O
for arm in ON2 CAP; do k=$([ $arm = ON2 ] && echo on2 || echo cap25)
 for A in F HO; do
  t=$Q/tasks_gpu/04_SCR_KAJR_FINSD05_${A}_gpu.task; o=$J/staged/04_SCR_KAJR_FIN${arm}05_${A}_gpu.task
  { echo "# 12-18 FIN${arm}05 (user 12-18 'Both'): FINSD05 (route SD .5) with $([ $arm = ON2 ] && echo '2-yr compact disease onset (was 3)' || echo 'mortality ceiling .25 (was .22) + looser recovery prior (logit sd 2, tau log sd 1)'); ledger 1102. F start = FINSD05 optimum."; cat $t; } \
   | sed -e "s#04_SCR_KAJR_FINSD05_${A}_gpu#04_SCR_KAJR_FIN${arm}05_${A}_gpu#g" -e "s#_jr_fin\.json#_jr_fin${k}.json#" > $o
  [ $A = HO ] && sed -i "s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FIN${arm}05_F_gpu/final_best_params.npz\"#" $o
  grep -oE "code_cand7jr5_[a-z0-9]+|_jr_fin[a-z0-9]*\.json|sigma0 [0-9.]+|^INIT=.*" $o | sort -u | tr '\n' ' '; echo
  cp $o $Q/tasks_gpu/
 done
done
cp $J/order_extra $J/order_extra.bak_1218h
sed -i 's/^FINNP05_F FINNP05_HO$/FINNP05_F FINNP05_HO\nFINON205_F FINCAP05_F FINON205_HO FINCAP05_HO/' $J/order_extra; tail -4 $J/order_extra
