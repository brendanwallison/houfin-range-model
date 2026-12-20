R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_F_gpu/seg1
python3 -c "
import json
L=[json.loads(l) for l in open('$R/trace.jsonl')]
for d in L[-12::3]: print(d['iteration'], round(d['objective'],2), 'gmax', round(d['grad_max'],3))
r=json.load(open('$R/result.json')); print({k:r[k] for k in r if k in ('status','message','converged','n_iter','success')})
" </dev/null
tail -4 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/AL2.out </dev/null | cut -c1-250
