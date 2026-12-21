J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
for d in $J/locks/*; do echo "$(basename $d): $(cat $d/who 2>/dev/null)"; done
sed -n 10,16p $J/roll.sh
