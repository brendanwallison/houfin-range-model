#!/bin/bash
# jr_env.sh (12-14): single source of truth for the CORRECTED final model (four verified code-error fixes on top of KA_FP_F).
# Sourced by mk_jr.sh, jr_job1.slurm, jr_job2.slurm, vi_task_jr.sh, smc_jr_run.sh.
B0=/work/07980/bwa386/ls6/houfin/research/takeover_claude; B=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/chainjr/dry; Q=$B/runs/cpuq; H=$B/hmc; JR=$B/runs/jr
VR=/scratch/07980/bwa386/houfin_vi; S=/scratch/07980/bwa386/houfin_cpuq/SCR; IJR=$B/inits/smcjr
CODE_JR=$B/code_cand7jr
# the four fixes (default-off switches in code_cand7jr). SW4 = BBL first-winter (k=0) fix: filled in when the writer's diff lands.
SW="HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1"
SW4="HOUFIN_BBL_K0=1"                                   # e.g. "HOUFIN_BBL_K0=1" -- MUST be set (or SW4_NONE=1) before READY
BBL_OLD=$B0/inits/bbl_adult_marray.npz
BBL_JR=${BBL_JR:-$BBL_OLD}               # rebuilt m-array from the k=0 fix, if it changes the data file
F_OLD=$S/04_SCR_KA_FP_F_gpu/seg1/best_params.npz   # KA_FP_F MAP (objective 206,824.2767): warm start of the corrected refit
F_JR=$S/04_SCR_KAJR_F_gpu; HO_JR=$S/04_SCR_KAJR_HO_gpu; APC_TASK_DIR=$S/04_SCR_APC_JR_gpu
F_BEST=$F_JR/final_best_params.npz      # written by job 1 when the refit is DONE (plan2.py); HO, APC, VI init from it
APC_JR=$IJR/apc_jr.npz
MASS_JR=$VR/ref/JR_mass.npz
READY=$JR/READY                          # written by hand only after diff/identity/smoke/md5 checks
READY_REF=$JR/READY_REF                  # written by hand after the SMC reference + flow-mean init are built and checked
DEADLINE_MAINT=$(date -d '2026-12-15 06:40' +%s)   # corral_switch reservation starts 12-15 07:00
jlog() { echo "$(date '+%m-%d %T') $(hostname -s) ${SLURM_JOB_ID:-x} $*" >> $JR/chain.log; }
