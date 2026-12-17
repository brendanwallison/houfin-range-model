#!/bin/bash
#SBATCH -J claude_diagstuck
#SBATCH -A DEB23008
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/final/diag_stuck_%j.out
# 11-29: user-approved test of the W3_R2 stuck point (DR / step jitter / dedup metric). PLAT and OUT come from the environment.
bash /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/diag_stuck_run.sh $PLAT $OUT
