B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; F=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H0_F_gpu
ls $F; python3 -c "import zipfile;print('bad',zipfile.ZipFile('$F/seg2/best_params.npz').testzip())"
cp -p $F/seg2/best_params.npz $F/final_best_params.npz; md5sum $F/final_best_params.npz; touch $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VS0H0_F_gpu
ssh -n -o BatchMode=yes c301-003 'for q in $(pgrep -u $USER -f "HERRC270K02VS0H0_F_gpu/seg3"); do c=$(ps -o args= -p $q | cut -c1-60); case "$c" in timeout*) echo "kill $q"; kill $q;; esac; done'
for i in $(seq 16); do grep -q 'VS0H0_HO_gpu START' $J/roll.log && break; sleep 10; done; tail -7 $J/roll.log | cut -c1-175
