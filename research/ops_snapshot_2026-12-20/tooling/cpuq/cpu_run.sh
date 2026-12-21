#!/bin/bash
# = levers/lev_cpu_run.sh (CPU JAX env for laplace_fit on development nodes); CODE overridable for the diagnostic copy.
set -euo pipefail
ROOT=/work/07980/bwa386/ls6/houfin
CODE=${CODE:-$ROOT/research/takeover_claude/code}
export HOUFIN_DATA=$SCRATCH/houfin/data HOUFIN_PROCESSED=$ROOT/processed
export PYTHONPATH="$CODE:$CODE/src:$CODE/scripts/viz:$CODE/research/exp/invasion_sandbox:$CODE/research/exp"
export DATA_CONFIG=$CODE/config/overlays/grid54_data.json
export HOUFIN_Z_FLOAT32=1 HOUFIN_MODEL_PRECISION=float64 SBX_PRECISION=float64 PYTHONUNBUFFERED=1
export SBX_STEP=step43_factor_p2_veit_s41
export SBX_REFINED=$HOUFIN_PROCESSED/model_results/refined_float64__age_map_float32_grid54_step43_factor_p2_veit_s41_quick90
export TAKEOVER_CODE_ROOT=$CODE
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=${THR:-8} OPENBLAS_NUM_THREADS=${THR:-8} MKL_NUM_THREADS=${THR:-8}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${THR:-8}"
export TMPDIR=/tmp/claude_cpuq_$$; mkdir -p $TMPDIR
cd $CODE
exec $ROOT/venv/bin/python "$@"
