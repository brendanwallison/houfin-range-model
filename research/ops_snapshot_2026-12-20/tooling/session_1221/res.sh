python3 - <<'PY'
import json,glob
for t in ('HERRC270SPL0K02_HO','HERRC270K02VS0H10_HO','HERRC270K02VS0H25_F','HERRC270K02VS0H25_HO'):
    for f in sorted(glob.glob(f'/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_{t}_gpu/seg[0-9]*/result.json'))[-1:]:
        j=json.load(open(f)); print(t,f.split('/')[-2],{k:j.get(k) for k in ('objective','gradient_l2','iterations','message')})
PY
grep -E "START|DONE|END|FAILED|lane" /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log | tail -8 | cut -c1-140
squeue -u bwa386 --start -o "%i %j %T %S %L"
