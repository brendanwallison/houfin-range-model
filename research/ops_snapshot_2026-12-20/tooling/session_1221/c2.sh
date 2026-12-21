J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ls -la --time-style=+%m-%d_%H:%M $J | grep -E "VIDWNS_MF3|HERRS50_PREP|HERRS50_MF1|HERRS50LO|HERRS50REL_MF1|HERRC270" 
grep -n "running_\|lock\|claim" $J/roll.sh | head -20
