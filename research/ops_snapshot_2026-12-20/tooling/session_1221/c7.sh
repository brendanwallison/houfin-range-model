VR=/scratch/07980/bwa386/houfin_vi; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
date
echo MF3; tail -2 $VR/runs/dwns_mf_s3/run.log | cut -c1-200
echo LO; grep -v "^ \|^$\|^This\|^If you" $VR/runs/h_HERRS50LO_prep_s0/run.log | tail -3 | cut -c1-200; ls -la --time-style=+%H:%M $VR/runs/h_HERRS50LO_prep_s0 | tail -4
echo HO; grep '^{' $SCR/04_SCR_KAJR_HERRC270_HO_gpu/seg1.log | tail -2 | cut -c1-200
ssh -n c301-003 "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; top -bn1 | head -12 | tail -6"
