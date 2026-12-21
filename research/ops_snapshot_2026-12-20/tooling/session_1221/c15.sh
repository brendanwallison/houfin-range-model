set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; ST=$B/runs/jr/staged
cp /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270_F_gpu/final_best_params.npz $B/inits/init_c270final.npz; md5sum $B/inits/init_c270final.npz
for a in S25 SPL0; do sed -i "s|INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270${a}_F_gpu/final_best_params.npz\"|INIT=\"$B/inits/init_c270final.npz\"|" $ST/04_SCR_KAJR_HERRC270${a}_F_gpu.task; grep -o 'INIT="[^"]*"' $ST/04_SCR_KAJR_HERRC270${a}_F_gpu.task; done
