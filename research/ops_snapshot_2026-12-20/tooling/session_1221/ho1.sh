SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
python3 - <<'PY'
import json,glob
for t in ('HERRC270SPL0K02_HO','FINDWNS05_HO','HERRC270S10_HO'):
    for f in sorted(glob.glob(f'/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_{t}_gpu/seg[0-9]*/result.json')):
        j=json.load(open(f)); print(t,f.split('/')[-2],{k:j.get(k) for k in ('objective','gradient_l2','iterations','message','start_objective')})
PY
grep SPL0K02_HO /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log | tail -2 | cut -c1-420; ls $SCR/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu; tail -c 200 $SCR/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu/seg2.log
