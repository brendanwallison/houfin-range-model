J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
tail -c 200 $J/order_extra | od -c | tail -5
ls -la $J/order_extra*; ls $Q/tasks_gpu | grep -i "NS05"
tail -8 $J/roll.log
squeue -u bwa386 -o "%.10i %.14P %.8T %.10M %.12L %R"
ls $J/locks
