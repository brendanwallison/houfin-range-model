ssh -o BatchMode=yes c304-001 'setsid nohup bash /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/pnj_node.sh > /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/pnj_node.out 2>&1 < /dev/null & disown; sleep 60; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader'
tail -2 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log
tail -3 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/logs/lanes.log
