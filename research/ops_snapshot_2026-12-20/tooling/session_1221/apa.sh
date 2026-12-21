cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/code_cand7jr5_finherr/research/exp/invasion_sandbox
grep -nE "_AP\b|adult_pa|adult_p_const|rounds" laplace_fit_diag.py | cut -c1-260 | head -40
echo; grep -rnlE "adult_pa" . ../../../../hmc/*.py | head; grep -nE "adult_pa|_AP\b" ../../../../hmc/*.py | cut -c1-200 | head -12
S=/scratch/07980/bwa386/houfin_cpuq/SCR
for x in 4FNA_F 4FNB_F 4FNC_F FINDWNS05_F FINDW05_F 4FNA_HO 4FNB_HO FINDWNS05_HO; do echo "$x: $(grep -ohE '"adult_p_fixed_mean": [0-9.]+' $S/04_SCR_KAJR_${x}_gpu/seg*.log | cut -c23-30 | tr '\n' ' ')"; done
