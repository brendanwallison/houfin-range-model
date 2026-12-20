date; squeue -u bwa386 -n claude_jr1,claude_jrF,claude_smc_B -o "%.10i %.12j %.8T %.10L %.12N %.20S"
R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu; tail -n 1 $R/seg1/trace.jsonl | python3 -c "import json,sys; r=json.loads(sys.stdin.readline()); print('it',r['iteration'],'obj',round(r['objective'],2),'gmax',round(r['grad_max'],2),'sec',r['sec'])"
F=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/final/SMC_FP_i2; tail -n 1 $F/legs.log; grep -c '"smc_stage"' $F/smc_trace.jsonl
