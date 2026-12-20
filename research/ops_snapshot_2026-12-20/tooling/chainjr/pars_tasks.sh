set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; SC=/scratch/07980/bwa386/houfin_cpuq/SCR; OVD=$B/refit1202/finch/scr/ov
T=$Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; TH=$Q/tasks_gpu/04_SCR_KAJR_HO_gpu.task
OVF=$(grep '^OV=' $T | cut -d'"' -f2); OVH=$(grep '^OV=' $TH | cut -d'"' -f2)
[ "$OVF" = "$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json" ] && [ "$OVH" = "$OVD/OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr.json" ]
mk(){ # name src ov init comment
  N=$Q/tasks_gpu/$1.task; test ! -e $N
  { echo "# $5"; grep -v '^INIT=\|^MAXIT=\|^RUNDIR=\|^OV=\|^export CODE=' $2
    grep '^export CODE=' $2 | sed 's#$# HOUFIN_FLOOR_N50=10#'
    echo "OV=\"$3\""; echo "INIT=\"$4\""; echo 'MAXIT="3000"'; echo "RUNDIR=\"$SC/$1\""; } > $N
  grep -c 'HOUFIN_NO_BLATE=1' $N >/dev/null; diff <(grep -v '^#' $2) <(grep -v '^#' $N) | grep '^[<>]' | cut -c1-200 | sed 's/^/   /'; echo "-- $1"; }
for a in spl0 amp5 amp5c; do A=$(echo $a | tr a-z A-Z)
  mk 04_SCR_KAJR_${A}_F_gpu $T $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_$a.json $SC/04_SCR_KAJR_F_gpu/final_best_params.npz "12-16 parsimony arm $A (user), corrected model, start = corrected F optimum, floor 10 x n50 as the other 12-15 arms"
  mk 04_SCR_KAJR_${A}_HO_gpu $TH $OVD/OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr_$a.json $SC/04_SCR_KAJR_${A}_F_gpu/final_best_params.npz "12-16 parsimony arm $A withheld twin, start = its own F optimum"
done
