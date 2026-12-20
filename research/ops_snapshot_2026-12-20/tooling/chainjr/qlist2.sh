J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ls $J | sed -n '50,200p' | tr '\n' ' '; echo
grep -n -E 'FINFKX|FINEXP|FINSD|_HO' $J/roll.sh | head -30
ls $J/locks 2>/dev/null
