squeue -u bwa386 -h -o "%.10i %.16j %.8T %.10L" </dev/null
R=/scratch/07980/bwa386/houfin_cpuq/SCR
for a in A2F_F; do f=$(ls -d $R/04_SCR_KAJR_${a}_gpu/seg*/ </dev/null | tail -1); tail -1 $f/trace.jsonl </dev/null | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print('$a', d['iteration'], round(d['objective'],1), 'gmax', round(d['grad_max'],2))"; done
tail -1 /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1/run.log </dev/null | cut -c1-200
tail -2 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log </dev/null
