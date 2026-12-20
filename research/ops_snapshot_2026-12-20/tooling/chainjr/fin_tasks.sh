B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; G=$Q/tasks_gpu; ST=$B/runs/jr/staged; mkdir -p $ST
SW="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
for A in FIN FINDW; do X="$SW"; C="# 12-17 $A (user 12-17): BOTH + native kernel shape together, on the next base (log-domain table, no departure cap, no age regularizer, dead coordinates dropped); warm start = NSHF final + BOTH n50/founders"
  [ $A = FINDW ] && { X="$X HOUFIN_DIS_NATW=1"; C="$C; + disease native-lineage covariate = native range + 432 km taper (user 12-17)"; }
  for s in F HO; do
    sed -e "s#code_cand7jr5fl\"#code_cand7jr5_fin\"#" -e "s#code_cand7jr5fl/#code_cand7jr5_fin/#" -e "s#HOUFIN_FLOOR_N50=10\$#HOUFIN_FLOOR_N50=10 $X#" \
        -e "s#_jr_both.json#_jr_fin.json#" -e "s#inits/init_both_KAJR_F280.npz#inits/init_fin_KAJR.npz#" -e "s#04_SCR_KAJR_BOTH_#04_SCR_KAJR_${A}_#g" -e "1i $C" \
        $G/04_SCR_KAJR_BOTH_${s}_gpu.task > $ST/04_SCR_KAJR_${A}_${s}_gpu.task
    bash -n $ST/04_SCR_KAJR_${A}_${s}_gpu.task && echo "ok $A $s"
    grep "^export CODE\|^OV\|^INIT\|^RUNDIR\|^PROG" $ST/04_SCR_KAJR_${A}_${s}_gpu.task | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/...FLOOR/' | cut -c1-260
  done; done
