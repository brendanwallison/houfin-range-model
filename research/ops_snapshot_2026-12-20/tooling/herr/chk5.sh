J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; VR=/scratch/07980/bwa386/houfin_vi
head -4 $J/order_extra | cat -A | cut -c1-200
grep -E "VIDWNS_MF3" $J/roll.log | tail -3
ls -d $VR/*/ | head -30
