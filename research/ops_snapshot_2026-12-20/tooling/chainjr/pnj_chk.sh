J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ls -la $J/pnj_node.out $J/PNJ.out 2>&1 </dev/null; cat $J/pnj_node.out </dev/null 2>/dev/null; ls /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/gpuq </dev/null | grep mvlock_c304
ssh -o BatchMode=yes -o ConnectTimeout=20 c304-001 'hostname; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader' </dev/null 2>&1
