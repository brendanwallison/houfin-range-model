d=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINDW05_F_gpu
[ -e $d/final_best_params.npz ] || cp -p $d/seg1/best_params.npz $d/final_best_params.npz
md5sum $d/final_best_params.npz $d/seg1/best_params.npz | cut -c1-8
