J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ssh -n -o BatchMode=yes v330-014 'for q in $(pgrep -u $USER -f "HERRC270K02VS0H25_HO_gpu/seg2"); do c=$(ps -o args= -p $q | cut -c1-60); case "$c" in timeout*) echo "kill $q"; kill $q;; esac; done'
for i in $(seq 14); do grep -q '4FNB_F_gpu START' $J/roll.log && break; sleep 8; done; tail -3 $J/roll.log | cut -c1-170; ls $J | grep 'failed_.*H25_HO'
ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H25_HO_gpu
