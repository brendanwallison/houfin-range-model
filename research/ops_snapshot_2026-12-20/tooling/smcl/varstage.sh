B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; OVD=$B/refit1202/finch/scr/ov
T=$Q/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task; grep -o 'HOUFIN_HERR_SCALE=[0-9.]*' $T
for a in KA HO_KA; do python3 $B/inits/mk_p01.py $OVD/OV_SCR_ddLw_c22_litad100_${a}_mv_FP_jr_finspl0k02.json $OVD/OV_SCR_ddLw_c22_litad100_${a}_mv_FP_jr_finp01.json; done
INIT0=$SCR/K02_hops_r3_seg2_215733.npz; cp $SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg2/best_params.npz $INIT0
mk(){ n=04_SCR_KAJR_HERRC270K02V$1_F_gpu; desc=$2; scale=$3; ov=$4; kl=$5
  sed -e "1s|.*|# 12-20 variant V$1 of the four-field sd-.2 model (SPL0K02): $desc (user 12-20: minor variations to reduce Allee knife edges; ledger 1173). Start = four-field restart-3 seg2 best (215,733.8)|" \
      -e "s|HOUFIN_HERR_SCALE=[0-9.]*|HOUFIN_HERR_SCALE=$scale|" -e "s|jr_finspl0k02.json|jr_$ov.json|" \
      -e "s|^INIT=.*|INIT=\"$INIT0\"|" -e "s|^RUNDIR=.*|RUNDIR=\"$SCR/$n\"|" $T > $Q/$n.task
  [ "$kl" = 1 ] && sed -i 's|^export CODE=|export HOUFIN_ALLEE_K_LEARN=1 HOUFIN_ALLEE_K_LOC=2.0 HOUFIN_ALLEE_K_SD=0.3 CODE=|' $Q/$n.task
  cp $Q/$n.task $J/staged/$n.task; mkdir -p $SCR/$n
  echo "== $n"; grep -oE 'HOUFIN_HERR_SCALE=[0-9.]*|HOUFIN_ALLEE_K_[A-Z]*=[0-9.]*|jr_fin[a-z0-9]*\.json|^INIT=.*|^RUNDIR=.*' $Q/$n.task | tr '\n' ' '; echo; }
mk H25 "error-field scale .5 -> .25" 0.25 finspl0k02 0
mk P01 "all four private-term sds .2 -> .1" 0.5 finp01 0
mk K2 "Allee aggregation k learned, log k ~ N(log 2, .3) (was fixed 3)" 0.5 finspl0k02 1
mk ALL "scale .25 + private sds .1 + learned k (log 2, .3)" 0.25 finp01 1
