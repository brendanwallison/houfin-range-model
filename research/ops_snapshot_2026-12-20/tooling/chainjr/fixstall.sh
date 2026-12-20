B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for c in code_cand7jr5fl code_cand7jr5_fl code_cand7jr5_fls code_cand7jr5_flm4 code_cand7jr5_flp; do echo -n "$c "; grep -c "add_argument('--perturb'" $B/$c/research/exp/invasion_sandbox/laplace_fit_diag.py; done
cp -p $Q/plan2.py $Q/plan2.py.bak1216s; cp $J/plan2_up.py $Q/plan2.py.new; python3 -c "import ast;ast.parse(open('$Q/plan2.py.new').read())" && mv $Q/plan2.py.new $Q/plan2.py
for f in $Q/tasks_gpu/04_SCR_KAJR_*_gpu.task $J/held_04_SCR_KAJR_AMP5_HO_gpu.task; do grep -q perturb_next $f || echo '[ -f "$RUNDIR/perturb_next" ] && EXTRA="$EXTRA --perturb .02 --seed $(cat $RUNDIR/perturb_next)"' >> $f; done
rm -f $Q/done/04_SCR_KAJR_AMP5_F_gpu; mv $J/held_04_SCR_KAJR_AMP5_HO_gpu.task $Q/tasks_gpu/04_SCR_KAJR_AMP5_HO_gpu.task
python3 $Q/plan2.py $SC/04_SCR_KAJR_AMP5_F_gpu 3000 x; ls $SC/04_SCR_KAJR_AMP5_F_gpu; cat $SC/04_SCR_KAJR_AMP5_F_gpu/perturb_next; echo
( RUNDIR=; EXTRA=; . $Q/tasks_gpu/04_SCR_KAJR_AMP5_F_gpu.task; echo "$EXTRA" | grep -o "perturb.*" )
python3 $Q/plan2.py $SC/04_SCR_KAJR_SD05_F_gpu 3000 x; python3 $Q/plan2.py $SC/04_SCR_KAJR_NOAGEP_F_gpu 1000 x; rm -f $SC/04_SCR_KAJR_NOAGEP_F_gpu/perturb_next
