J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ssh -n -o BatchMode=yes c301-003 "pgrep -u bwa386 -af 'python.*VS0K1_F_gpu/seg2' | cut -c1-120; pkill -TERM -u bwa386 -f 'python.*VS0K1_F_gpu/seg2'; sleep 15; pgrep -u bwa386 -fc 'python.*VS0K1_F_gpu/seg2'"
sleep 20; tail -6 $J/roll.log | cut -c1-330; cat $J/failed_*VS0K1* 2>/dev/null; ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0K1_F_gpu
