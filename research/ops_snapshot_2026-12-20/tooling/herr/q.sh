J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
squeue -u bwa386 -o "%.10i %.12P %.20j %.8T %.10L %R" 
tail -4 $J/roll_*.log 2>/dev/null | grep -E "START|DONE|END" | tail -8
SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for a in HERRS50REL_F HERRS25_HO CAPNS05_HO; do l=$(ls -t $SC/04_SCR_KAJR_${a}_gpu/seg*.log | head -1); echo "$a $(grep '"iteration"' $l | tail -1 | cut -c1-60)"; done
for v in $(ls -d /scratch/07980/bwa386/houfin_vi/*MF* 2>/dev/null); do echo $v; ls -t $v | head -3; done
