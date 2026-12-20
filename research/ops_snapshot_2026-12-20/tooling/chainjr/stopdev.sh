R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu; JR=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
tail -n 1 $R/seg1/trace.jsonl | python3 -c "import json,sys; r=json.loads(sys.stdin.readline()); print('dev at stop: it',r['iteration'],'obj',round(r['objective'],2),'gmax',round(r['grad_max'],2))"
scancel 3677995; echo "scancel rc $?"; echo "$(date '+%m-%d %T') dev refit 3677995 stopped by hand (user 12-14: start job 1's five-fix refit now)" >> $JR/chain.log
sleep 20; squeue -u bwa386 -n claude_jr1,claude_jrF -o "%.10i %.12j %.8T %.10L %.12N"
