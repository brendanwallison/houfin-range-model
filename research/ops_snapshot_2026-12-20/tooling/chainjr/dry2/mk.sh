mk(){ # name tree envs initF src comment
  N=$Q/tasks_gpu/$1.task; test ! -e $N
  { echo "# $6"; grep -v '^INIT=\|^MAXIT=\|^RUNDIR=\|^PROG=\|^export CODE=' $5
    grep '^export CODE=' $5 | sed "s#code_cand7jr5\"#$2\"#; s#\$# HOUFIN_FLOOR_N50=10 $3#"
    grep '^PROG=' $5 | sed "s#code_cand7jr5/#$2/#"
    echo "INIT=\"$4\""; echo 'MAXIT="3000"'; echo "RUNDIR=\"$SC/$1\""; } > $N
  grep -q "^export CODE=.*$2\"" $N && grep -q "^PROG=.*$2/" $N || { echo "TREE SWAP FAILED $1"; rm -f $N; exit 1; }
  grep -E '^(export CODE|PROG|OV|INIT|RUNDIR)' $N | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/ ... HOUFIN_FLOOR/' | cut -c1-240; }
FB=$SC/04_SCR_KAJR_F_gpu/final_best_params.npz
