B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; P=$B/runs/cpuq/plan2.py; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
cp $P $P.bak_1221
python3 - $P <<'PY'
import sys
p=sys.argv[1]; t=open(p).read(); a="init = INIT\nfor s in reversed(segs):"
assert t.count(a)==1
t=t.replace(a,"""# 12-21: last segment cut by the time limit (no result.json) -> a perturb_next left from the stall before it is stale; without this the
# next segment restarts perturbed from the timed-out segment's progress
if last and not os.path.exists(f'{last}/result.json') and os.path.exists(f'{last}/best_params.npz') and os.path.exists(f'{R}/perturb_next'): os.remove(f'{R}/perturb_next')
"""+a); open(p,'w').write(t)
PY
r=$SCR/04_SCR_KAJR_HERRC270K02VS0H10_F_gpu
python3 $P $r 6000 x; ls $r
echo "stall case still writes:"; cp -r $SCR/04_SCR_KAJR_HERRC270K02VS0K1_F_gpu $SCR/tst_04_SCR_KAJR_k1; rm -f $SCR/tst_04_SCR_KAJR_k1/perturb_next; python3 $P $SCR/tst_04_SCR_KAJR_k1 6000 x; ls $SCR/tst_04_SCR_KAJR_k1; rm -rf $SCR/tst_04_SCR_KAJR_k1
echo "earlier segments hit by this (restart after a timed-out segment that followed a stall):"
grep -lE 'perturb' $SCR/04_SCR_KAJR_*/seg*.log 2>/dev/null | head
cat $P
