S=/scratch/07980/bwa386/houfin_cpuq/SCR; D=$S/04_SCR_KAJR_4FNC_F_gpu
for s in seg1 seg2; do echo "== $s"; grep -E '"stage": "(natal|natal_init|encounter_type_init|natal_report_hyde|natal_live_effort|natal_intermediate_moves|else_leave_init|native_leave_init|bbl_init|depf_init|report_hyde|natal_report_hyde_public_only|harness_dropped_deterministic_latents|info0|drop_dead_tail)"' $D/$s.log | cut -c1-700; done
/work/07980/bwa386/ls6/houfin/venv/bin/python - <<'P'
import numpy as np
D='/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_4FNC_F_gpu/'
a=np.load(D+'seg1/best_params.npz');b=np.load(D+'seg2/best_params.npz')
print('only seg1',set(a.files)-set(b.files),'only seg2',set(b.files)-set(a.files))
for k in a.files:
  if k in b.files and a[k].size<=6: 
    d=np.abs(np.ravel(a[k]-b[k])).max()
    if d>1e-3: print(k,np.ravel(a[k]),np.ravel(b[k]))
for k in a.files:
  if 'natal' in k or 'enc' in k or 'g_' in k: print(k,a[k].shape,np.ravel(a[k])[:6],np.ravel(b[k])[:6] if k in b.files else None)
P
cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/code_cand7jr5_finherr/research/exp/invasion_sandbox; grep -nE "natal_init|natal\.[a-z_]+'|g_adult|encounter_type_init" laplace_fit_diag.py | cut -c1-230 | head -50
