import numpy as np
b=np.load('/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/herr_basis_k12.npz')
Phi,V,sds=b['Phi'],b['V'],b['sd_static']; rng=np.random.default_rng(0)
r=[np.sqrt(((Phi@((rng.standard_normal((791,12))*sds)@V.T))**2).sum(-1).mean()) for _ in range(20)]
print('prior-expected static rms ||dZ|| at scale 1: %.3f (sd over draws %.3f)'%(np.mean(r),np.std(r)))
for nm,f in [('HERRPIN05','/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRPIN05_F_gpu/seg2.npz'),('HERR05','/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERR05_F_gpu/seg4.npz')]:
    p=np.load(f); print(nm,'raw coefficient rms: static %.3f drift %.3f (prior 1)'%(np.sqrt((p['herr_a_raw']**2).mean()),np.sqrt((p['herr_g_raw']**2).mean())))
