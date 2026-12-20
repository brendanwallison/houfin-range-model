set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for s in F HO; do src=$Q/04_SCR_KAJR_MIX_${s}_gpu.task; dst=$Q/04_SCR_KAJR_MIX82_${s}_gpu.task; test ! -e $dst
  { echo "# 12-16 user: mixture with a decade-earlier end-year prior centre, x ~ N(1982, 2) (else = MIX)"; cat $src; } | \
    sed 's/HOUFIN_INTRO_MIX_XLOC=1992/HOUFIN_INTRO_MIX_XLOC=1982/; s#04_SCR_KAJR_MIX_F_gpu/final_best_params#04_SCR_KAJR_MIX82_F_gpu/final_best_params#; s#^RUNDIR="'$SC'/04_SCR_KAJR_MIX_#RUNDIR="'$SC'/04_SCR_KAJR_MIX82_#' > $dst
  grep -c 'HOUFIN_INTRO_MIX_XLOC=1982' $dst; grep '^INIT=\|^RUNDIR=\|^MAXIT=' $dst
  diff <(grep -v '^#' $src | tr ' ' '\n') <(grep -v '^#' $dst | tr ' ' '\n') | grep '^[<>]'
done
echo "MIX82_F MIX82_HO" >> $J/order_extra; cat $J/order_extra
cd $J; SLURM_JOB_ID=0; . ./roll.sh; for x in MIX82_F MIX82_HO; do echo "$x ready=$(ready $x && echo y || echo n)"; done
