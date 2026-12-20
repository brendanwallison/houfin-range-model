grep -h "GPU 04_SCR_KA" /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/logs/lanes.log | grep " START \| END " | awk '{print $1, $4, $5, $6, $(NF>=8?8:NF)}' | tail -40
