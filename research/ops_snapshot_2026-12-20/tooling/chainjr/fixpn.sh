B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
Q=$B/runs/cpuq; J=$B/runs/jr
module load python3 >/dev/null 2>&1
cat > /tmp/fixpn_$$.py <<'PY'
import sys
old='[ -f "$RUNDIR/perturb_next" ] && EXTRA="$EXTRA --perturb .02 --seed $(cat $RUNDIR/perturb_next)"'
new='[ -f "$RUNDIR/perturb_next" ] && { EXTRA="$EXTRA --perturb .02 --seed $(cat $RUNDIR/perturb_next)"; rm -f "$RUNDIR/perturb_next"; }'
n=0
for f in sys.argv[1:]:
    s=open(f).read()
    if old in s and new not in s:
        open(f,'w').write(s.replace(old,new)); n+=1
print('changed',n,'of',len(sys.argv)-1)
PY
python3 /tmp/fixpn_$$.py $Q/tasks_gpu/04_SCR_KAJR_*.task $(ls $J/held_04_SCR_KAJR_*.task 2>/dev/null) </dev/null
grep -h perturb_next $Q/tasks_gpu/04_SCR_KAJR_AMP5_HO_gpu.task
bash -n $Q/tasks_gpu/04_SCR_KAJR_AMP5_HO_gpu.task && echo syntax ok
