B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
F=$SC/04_SCR_KAJR_HERRC270SPL0K02_F_gpu; H=$SC/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu
L='[ -f "$RUNDIR/perturb_next" ] && { EXTRA="$EXTRA --perturb .02 --seed $(cat $RUNDIR/perturb_next)"; rm -f "$RUNDIR/perturb_next"; }'
for v in F HO; do for d in $Q/tasks_gpu $J/staged; do t=$d/04_SCR_KAJR_HERRC270SPL0K02_${v}_gpu.task; grep -q perturb_next $t || echo "$L" >> $t; tail -1 $t | cut -c1-60; done; done
rm -f $Q/done/04_SCR_KAJR_HERRC270SPL0K02_F_gpu
mkdir -p $F/stalled_1220 && mv $F/seg1 $F/seg1.log $F/final_best_params.npz $F/stalled_1220/
echo 10 > $F/perturb_next; ls $F
ssh -o BatchMode=yes c301-001 "pkill -TERM -f 'HERRC270SPL0K02_HO_gpu/seg1'" </dev/null; sleep 25
ssh -o BatchMode=yes c301-001 "pgrep -af HERRC270SPL0K02 | grep -v pgrep | cut -c1-120" </dev/null
mkdir -p $H/stalled_1220 && mv $H/seg1 $H/seg1.log $H/stalled_1220/ 2>/dev/null; ls $H
tail -4 $J/roll.log | cut -c1-200
