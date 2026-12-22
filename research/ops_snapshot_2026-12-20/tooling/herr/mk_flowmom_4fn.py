"""herr/mk_flowmom_4fn.py (12-21 copy for the simplified four-field leader 4FNC_F; orig 12-19, = vifin/mk_flowmom.py for the leader; wall cut ref_U + 3,200 = the FIN cut 210k relative to its ref_U): flow-moment Gaussian SMC/VI reference, rebuilt from its ledger-814 definition:
H = inverse covariance of flow draws with U_abs < 210k, centre = their mean, cal_s = 1, eig of H; x0_init / ref_U copied from
the Hessian mass file (vi_fit's checks). usage: mk_flowmom.py OUT MASS DRAWS [DRAWS ...]
Validation: rebuilt from fin_flow2_s1+s2 with FIN_mass_c it must reproduce FIN_flowmom_mean.npz."""
import sys, numpy as np
V = '/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/'
out, mass, draws = sys.argv[1], sys.argv[2], sys.argv[3:]
X = []
for d in draws:
    z = np.load(V + d + '/draws.npz'); ok = np.isfinite(z['U_abs']) & (z['U_abs'] < float(np.load(V + mass)['ref_U']) + 3200.); X.append(z['x'][ok])
X = np.concatenate(X); n = len(X)
x0 = X.mean(0); C = np.cov(X, rowvar=False); H = np.linalg.inv(C); H = .5 * (H + H.T)
ev, Vv = np.linalg.eigh(H)
m = np.load(V + mass, allow_pickle=True)
note = f"12-21 leader 4FNC_F Gaussian ref: cov of {'+'.join(draws)} draws (U<ref_U+3200, n={n}), centre=mean (mk_flowmom.py)"
np.savez_compressed(V + out, H=H, x0=x0, names=m['names'], eig_V=Vv, eig_ev=ev, cal_s=np.ones_like(x0), n_draws=n, note=note,
                    x0_init=m['x0_init'], ref_U=m['ref_U'])
print(out, 'n_draws', n, 'eig min/max', ev.min(), ev.max(), 'cond', ev.max() / ev.min())
