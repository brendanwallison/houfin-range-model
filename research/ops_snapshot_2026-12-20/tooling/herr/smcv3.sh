B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
ls -la $B/inits/smcjr/ $B/inits/smcfin/ 2>/dev/null
grep -rl "smcref_flowmean" $B/hmc $B/runs/jr/*.sh $B/inits 2>/dev/null | grep -v "\.npz" | head
