B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
NSF=$SC/04_SCR_KAJR_FINDWNS05_F_gpu/final_best_params.npz
for arm in ON2NS05 CAPNS05; do k=$([ $arm = ON2NS05 ] && echo on2 || echo cap25)
 for A in F HO; do t=$Q/04_SCR_KAJR_FINDWNS05_${A}_gpu.task; o=$J/staged/04_SCR_KAJR_${arm}_${A}_gpu.task
  { echo "# 12-18 ${arm} (user 12-18: leader = field-free FINDWNS05): $([ $k = on2 ] && echo '2-yr compact onset' || echo 'cap .25 + looser recovery prior') on the field-free leader; ledger 1112. F start = FINDWNS05 optimum."; cat $t; } \
   | sed -e "s#04_SCR_KAJR_FINDWNS05_${A}_gpu#04_SCR_KAJR_${arm}_${A}_gpu#g" -e "s#_jr_fin\.json#_jr_fin${k}.json#" > $o
  if [ $A = F ]; then sed -i "s#^INIT=.*#INIT=\"$NSF\"#" $o; else sed -i "s#^INIT=.*#INIT=\"$SC/04_SCR_KAJR_${arm}_F_gpu/final_best_params.npz\"#" $o; fi
  ov=$(grep '^OV=' $o | cut -d'"' -f2)
  echo "$arm $A: $(grep -oE 'HOUFIN_NO_WSEV=1|HOUFIN_DIS_NATW=1' $o | sort -u | tr '\n' ' ') $(basename $ov) $([ -e $ov ] && echo ok || echo MISSING) $(grep '^INIT' $o | sed 's#.*SCR/##')"
  cp $o $Q/
 done; done
cp $J/order_extra $J/order_extra.bak_1218j; echo "ON2NS05_F CAPNS05_F ON2NS05_HO CAPNS05_HO" >> $J/order_extra; tail -3 $J/order_extra
