mk(){ # name tree envs initF src comment
  N=$Q/tasks_gpu/$1.task; test ! -e $N
  { echo "# $6"; grep -v '^INIT=\|^MAXIT=\|^RUNDIR=\|^PROG=\|^export CODE=' $5
    grep '^export CODE=' $5 | sed "s#code_cand7jr5\"#$2\"#; s#\$# HOUFIN_FLOOR_N50=10 $3#"
    grep '^PROG=' $5 | sed "s#code_cand7jr5/#$2/#"
    echo "INIT=\"$4\""; echo 'MAXIT="3000"'; echo "RUNDIR=\"$SC/$1\""; } > $N
  grep -q "^export CODE=.*$2\"" $N && grep -q "^PROG=.*$2/" $N || { echo "TREE SWAP FAILED $1"; rm -f $N; exit 1; }
  grep -E '^(export CODE|PROG|OV|INIT|RUNDIR)' $N | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/ ... HOUFIN_FLOOR/' | cut -c1-240; }
FB=$SC/04_SCR_KAJR_F_gpu/final_best_params.npz
mk 04_SCR_KAJR_SD05_F_gpu code_cand7jr5fl "" $FB $T "12-15 route-effect SD fixed 0.5 (user: larger step than .8; offsets 4x as costly as at 1.0); corrected model; warm start corrected F final"
for n in 04_SCR_KAJR_SD05_F_gpu; do f=$Q/tasks_gpu/$n.task; c=$(grep -c -- '--sigma0 1.0' $f); [ "$c" = 1 ] || { echo "SIGMA FLAG COUNT $c in $n"; rm -f $f; exit 1; }; sed -i 's/--sigma0 1\.0/--sigma0 0.5/' $f; grep -o -- '--fix_sigma --sigma0 [0-9.]*' $f; done
