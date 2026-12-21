R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_4FNB_F_gpu/seg1/best_params.npz $R/4FNB_now.npz
/home/breallis/houfin/venv/bin/python -I - <<PY
import numpy as np
A=np.load('$R/4FNA_final.npz'); S=np.load('$R/4FNB_start.npz'); N=np.load('$R/4FNB_now.npz')
print('param: start B / B now / A final')
for k in ('alpha_a','alpha_j','alpha_f','alpha_k','n50_raw','native_leave_juv','native_leave_ad','else_leave_juv','natk_shape_z_juv','disease_mu_sev','w_scale_raw'): print(k,np.round(np.ravel(S[k]),2),np.round(np.ravel(N[k]),2),np.round(np.ravel(A[k]),2))
c=lambda x,y:np.corrcoef(x.ravel(),y.ravel())[0,1]
for k in ('manifold_factor','field_corr_deviation','observer_route_eps'): print(k,'corr with A: start %.3f now %.3f'%(c(S[k],A[k]),c(N[k],A[k])))
PY
