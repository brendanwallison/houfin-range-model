B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; VR=/scratch/07980/bwa386/houfin_vi
grep -nE "sigma0|INIT|init|FINDWNS|MAP|ref" $B/hmc/vi_task_dwns.sh | head -12
ls $VR | grep -i dwns; for d in $VR/*DWNS*; do echo "== $d"; ls $d | head; done 2>/dev/null | head -40
