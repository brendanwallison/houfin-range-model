J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cat $J/roll.sh
grep -n "state.pkl\|resume" /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/vi_fit.py | head
grep -a "prep\|mf1\|mf2" $J/chain.log | head -8
