# project a fitted HERR error field (fine basis) onto a coarse basis; write a params npz for the coarse arm
import numpy as np, sys
src, fine, coarse, out, scale = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
p = dict(np.load(src)); F = np.load(fine); C = np.load(coarse)
Pc = np.linalg.pinv(C['Phi'], rcond=1e-6)
for raw, sdk in (('herr_a_raw', 'sd_static'), ('herr_g_raw', 'sd_drift')):
    a = p[raw] * scale * F[sdk]                       # (nb, 12) coefficients in fine V
    E = F['Phi'] @ (a @ F['V'].T)                     # (cells, 64) error in Z space
    ac = Pc @ E @ C['V']                              # (nb_c, 12)
    Ec = C['Phi'] @ (ac @ C['V'].T)
    print(raw, 'rms fine', float(np.sqrt((E**2).sum(1).mean())), 'rms coarse', float(np.sqrt((Ec**2).sum(1).mean())),
          'captured', float((Ec * E).sum() / (E**2).sum()))
    p[raw] = ac / (scale * C[sdk])
    print('  coarse raw rms', float(np.sqrt((p[raw]**2).mean())), 'fine raw rms', float(np.sqrt((np.load(src)[raw]**2).mean())))
np.savez(out, **p)
