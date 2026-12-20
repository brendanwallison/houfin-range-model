JR=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
mv $JR/READY $JR/READY.4fix_withdrawn_1220 && echo "READY withdrawn"; echo "$(date '+%m-%d %T') READY withdrawn by hand: fifth fix (Z7 HOUFIN_SPINUP_RES_CARRY) pending" >> $JR/chain.log
squeue -u bwa386 -n claude_jr1,claude_jrF -o "%.10i %.12j %.8T %.10L %.20R"
