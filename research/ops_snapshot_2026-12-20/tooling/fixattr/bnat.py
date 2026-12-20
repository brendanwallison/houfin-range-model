import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/'
for n,f in [('corrected',R+'SCREEN/fits/KAJR5_final/best_params.npz'),('NSHF',R+'ROLL/04_SCR_KAJR_NSHF_F_gpu/seg1.npz'),('BOTH',R+'ROLL/04_SCR_KAJR_BOTH_F_gpu/seg1.npz')]:
    p=np.load(f); r=float(p['disease_b_native_raw']); print(n,'b_native_raw %.3f -> b_native %.3f'%(r,-np.log1p(np.exp(r))), 'w_sev sd %.3f'%np.std(p['disease_w_sev']), 'mu_sev', np.round(p['disease_mu_sev'],3) if 'disease_mu_sev' in p else '')
