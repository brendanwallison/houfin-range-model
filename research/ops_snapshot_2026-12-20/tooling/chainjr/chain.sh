# 12-16: chain() now runs a shared rolling lane (roll.sh); the arm argument is ignored (lanes claim tasks in ORDER).
. /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.sh
chain(){ lane $1; }
