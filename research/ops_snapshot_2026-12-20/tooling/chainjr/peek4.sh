squeue -u bwa386 -h -o "%.10i %.15j %.8T %.10L" </dev/null
R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_PNJ_F_gpu
grep -m1 '"stage": "start"' $R/seg1.log </dev/null | grep -o '"objective": [0-9.]*'
tail -1 $R/seg1/trace.jsonl </dev/null 2>/dev/null | grep -o '"iteration": [0-9]*, "objective": [0-9.]*'
grep -c Traceback $R/seg1.log </dev/null
for r in jr_mf_s1 jr_mf_s2; do tail -1 /scratch/07980/bwa386/houfin_vi/runs/$r/trace.jsonl </dev/null | grep -o '"step": [0-9]*'; done
tail -1 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log </dev/null
