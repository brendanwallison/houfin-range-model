#!/bin/bash
# (run ON TACC) n50-learnable refits on code_prior (prior N(-3.756, .10)): a = alone, b = + cell-leaving priors; held-out twins.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; C=$B/code_prior; Q=$B/runs/cpuq; G=$B/runs/gpuq
mk() { t=$1; ov=$2; init=$3
cat > $Q/tasks_gpu/$t.task <<EOT
export CODE="$C"
PROG="$C/research/exp/invasion_sandbox/laplace_fit_diag.py"
OV="$C/ov/$ov"
INIT="$init"
MAXIT="5000"
RUNDIR="/scratch/07980/bwa386/houfin_cpuq/MV/$t"
EXTRA="--natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
EOT
printf '#!/bin/bash\nbash %s/mv_solo.sh %s\n' $G $t > $G/pending/a_00000_r_refit_$t.sh.tmp && mv $G/pending/a_00000_r_refit_$t.sh.tmp $G/pending/a_00000_r_refit_$t.sh
echo queued $t; }
MB=/scratch/07980/bwa386/houfin_cpuq/MV/02_MV_PK_1116_modeB/seg1/best_params.npz
MH=/scratch/07980/bwa386/houfin_cpuq/MV/02_MV_PK_1116_modeB_HO/seg1/best_params.npz
mk ALLEE_a OV_prior_allee_a.json $MB; mk ALLEE_b OV_prior_allee_b.json $MB
mk ALLEE_a_HO OV_prior_allee_a_HO.json $MH; mk ALLEE_b_HO OV_prior_allee_b_HO.json $MH
