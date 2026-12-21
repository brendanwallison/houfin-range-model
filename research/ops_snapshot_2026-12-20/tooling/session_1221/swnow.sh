R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINDWNS05SW_F_gpu/seg1/best_params.npz $R/fdpts/LDRSW_now.npz
/home/breallis/houfin/venv/bin/python -I - <<PY
import numpy as np
A=np.load('$R/fdpts/LDRSW_start.npz'); N=np.load('$R/fdpts/LDRSW_now.npz'); L=np.load('$R/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz')
print('param: leader / start / now')
for k in ('alpha_a','alpha_j','alpha_f','alpha_k','n50_raw','native_leave_juv','native_leave_ad','natk_shape_z_juv','w_scale_raw'): print(k,np.round(np.ravel(L[k]),2),np.round(np.ravel(A[k]),2),np.round(np.ravel(N[k]),2))
PY
