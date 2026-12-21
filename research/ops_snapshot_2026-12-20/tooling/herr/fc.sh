cd /mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
for f in log_t_FINDWNS05_final.txt log_t_FINDW05_final.txt log_t_C270SPL0_final.txt log_t_C270S10_final.txt log_t_C270S25_final.txt log_t_C270SPL0K02_start.txt log_t_K02GRAD.txt; do
 [ -f $f ] && echo "$f $(grep -oE '"field_corr_(rho|cost)_k": [0-9.e-]+' $f | head -2 | tr '\n' ' ')"; done
