J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
date; squeue -u bwa386 --start -o '%i %P %j %T %M %S %R' </dev/null; for f in $J/locks/*; do [ -e "$f" ] && echo "lock $(basename $f)"; done
