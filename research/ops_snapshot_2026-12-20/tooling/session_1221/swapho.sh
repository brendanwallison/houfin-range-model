J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
ls $J/locks; ls $SCR/${p}HERRC270SPL0K02_HO_gpu $SCR/${p}HERRC270SPL0K02_HO_gpu/seg2
squeue -h -u bwa386 -t R -o "%i %N"
ssh -n -o BatchMode=yes v330-014 "pkill -TERM -u bwa386 -f 'python.*[V]S0H10R_F_gpu/seg1'; sleep 25; pgrep -u bwa386 -fc 'python.*[V]S0H10R_F_gpu/seg1'"
sleep 15; tail -3 $J/roll.log | cut -c1-340; ls $SCR/${p}HERRC270K02VS0H10R_F_gpu $SCR/${p}HERRC270K02VS0H10R_F_gpu/seg1 $SCR/${p}HERRC270SPL0K02_HO_gpu
