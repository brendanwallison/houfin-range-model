F=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/dwns/dwns_i1
echo "Q $(squeue -h -u bwa386 -n smc_dwns -o '%i:%T:%M:%R' </dev/null | tr '\n' ' ')"
echo "NST $(grep -c '"smc_stage"' $F/smc_trace.jsonl 2>/dev/null </dev/null || echo 0)"
echo "NEX $(grep -c 'exit rc' $F/legs.log 2>/dev/null </dev/null || echo 0)"
echo "NSTART $(grep -c 'start job' $F/legs.log 2>/dev/null </dev/null || echo 0)"
echo "TB $(grep -c -i 'Traceback\|REFUSE' $F/run.log $F/legs.log 2>/dev/null </dev/null | awk -F: '{s+=$2} END{print s+0}')"
echo "APC $(grep -m1 -i 'natal_apc' $F/run.log 2>/dev/null </dev/null | cut -c1-200)"
echo "INIT $(grep -m1 '"smc_init"' $F/smc_trace.jsonl 2>/dev/null </dev/null | cut -c1-400)"
python3 - $F/smc_trace.jsonl <<'P' 2>/dev/null
import json,sys
L=[json.loads(l) for l in open(sys.argv[1]) if '"smc_stage"' in l]
for r in L[-3:]:
    print("STG n=%d b=%.4f acc=%.2f h=%.4f uniq=%s distinct=%s lines=%s frozen=%s Uq=%s walls=%s/%s hrs=%.1f"%(r['n_stage'],r['b'],r['accept'],r['h'],r.get('unique_after_resample'),r.get('distinct_after_moves'),r.get('n_ancestral_lines'),r.get('frozen'),r.get('U_q'),r.get('wall_nonfinite'),r.get('wall_bigdH'),r.get('hours',0)))
if L:
    r=L[-1]; a=[]
    if r['accept']<.3: a.append('accept<.3')
    if (r.get('distinct_after_moves') or 128)<96: a.append('distinct<96')
    if (r.get('n_ancestral_lines') or 99)<20: a.append('lines<20')
    if (r.get('frozen') or 0)>12: a.append('frozen>12')
    if len(L)>1 and r['b']-L[-2]['b']<1e-3: a.append('db<1e-3')
    print("ALERT "+(",".join(a) if a else "none"))
P
tail -c 250 $F/run.log 2>/dev/null </dev/null | tr '\n' ' '
