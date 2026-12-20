"""Per-parameter breakdown of the leader flow's importance weights (k-hat ~4.2).
Which coordinates make p/q blow up: (1) coordinates extreme in the dominant draws, (2) corr(logw, z^2) (q too narrow),
corr(logw, z) (q off-centre), (3) Laplace-eigendirection variance ratios q/Laplace, (4) seed-to-seed disagreement."""
import json, re, sys
import numpy as np
D = '/mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS/'
lab = json.load(open(D + 'dwns_flow2_s1/labels.json'))['labels']
grp = [re.split(r'[\[.]', s)[0] if not s.startswith(('cbc_', 'specimens')) else s.split('[')[0].split('.')[0] for s in lab]
M = np.load(D + 'DWNS_mass.npz'); x0 = M['x0']; V = M['eig_V']; ev = M['eig_ev']
out = []
def P(*a):
    s = ' '.join(str(v) for v in a); print(s); out.append(s)

runs = {}
for r in ['dwns_flow2_s1', 'dwns_flow2_s2', 'dwns_mf_s1']:
    z = np.load(D + r + '/draws.npz'); x = z['x']; lw = z['logw']
    ok = np.isfinite(lw) & np.all(np.isfinite(x), 1); x, lw = x[ok], lw[ok]
    runs[r] = (x, lw)
    w = np.exp(lw - lw.max()); w /= w.sum(); o = np.argsort(-w)
    P(f'\n## {r}: n={ok.sum()} k_hat={float(z["k_hat"]):.2f}  ESS={1/np.sum(w**2):.1f}  top1 {w[o[0]]:.3f} top3 {w[o[:3]].sum():.3f} top10 {w[o[:10]].sum():.3f}')
    P(f'logw spread: sd {lw.std():.1f}, max-median {lw.max()-np.median(lw):.1f}')
    mu, sd = x.mean(0), x.std(0) + 1e-12; zz = (x - mu) / sd
    # (1) dominant draws: coordinates with largest |z|
    for i in o[:3]:
        big = np.argsort(-np.abs(zz[i]))[:8]
        P(f'  draw w={w[i]:.3f}: ' + ', '.join(f'{lab[j]} {zz[i, j]:+.1f}' for j in big))
    # (2) correlations
    lwc = lw - lw.mean()
    c2 = np.array([np.corrcoef(lwc, zz[:, j] ** 2)[0, 1] for j in range(x.shape[1])])
    c1 = np.array([np.corrcoef(lwc, zz[:, j])[0, 1] for j in range(x.shape[1])])
    P('  top corr(logw, z^2) [q too narrow]: ' + ', '.join(f'{lab[j]} {c2[j]:+.2f}' for j in np.argsort(-c2)[:10]))
    P('  top |corr(logw, z)| [q off-centre]: ' + ', '.join(f'{lab[j]} {c1[j]:+.2f}' for j in np.argsort(-np.abs(c1))[:10]))
    # by group: max c2 and summed c2>0
    gs = sorted(set(grp))
    gstat = sorted(((max(c2[[k for k in range(len(lab)) if grp[k] == g]]), g, sum(1 for k in range(len(lab)) if grp[k] == g)) for g in gs), reverse=True)
    P('  groups by max corr(logw,z^2): ' + ', '.join(f'{g}({n}) {m:+.2f}' for m, g, n in gstat[:12]))
    # (3) Laplace eigendirections: y = V^T (x - x0) * sqrt(ev) ~ N(0,1) under Laplace (positive ev only)
    pos = ev > 0
    y = ((x - x0) @ V[:, pos]) * np.sqrt(ev[pos]); vr = y.var(0); my = y.mean(0)
    cy = np.array([np.corrcoef(lwc, (y[:, j] - my[j]) ** 2)[0, 1] for j in range(y.shape[1])])
    P(f'  Laplace dirs: {pos.sum()} positive of {len(ev)}; q/Laplace var ratio quantiles 5/50/95% {np.percentile(vr,5):.3f}/{np.median(vr):.3f}/{np.percentile(vr,95):.3f}; |mean| > 2: {(np.abs(my) > 2).sum()}')
    idx = np.where(pos)[0]
    for j in np.argsort(-cy)[:5]:
        v = V[:, idx[j]]; top = np.argsort(-np.abs(v))[:4]
        P(f'    dir ev={ev[idx[j]]:.3g} corr(logw,y^2) {cy[j]:+.2f} var ratio {vr[j]:.3f} mean {my[j]:+.2f}; loads ' + ', '.join(f'{lab[k]} {v[k]:+.2f}' for k in top))

# (4) seeds
(xa, _), (xb, _) = runs['dwns_flow2_s1'], runs['dwns_flow2_s2']
d = (xa.mean(0) - xb.mean(0)) / np.sqrt(0.5 * (xa.var(0) + xb.var(0)))
sr = xa.std(0) / xb.std(0)
P('\n## flow seed 1 vs 2: |mean diff|/sd quantiles 50/95/max ' + f'{np.median(np.abs(d)):.2f}/{np.percentile(np.abs(d),95):.2f}/{np.abs(d).max():.2f}')
P('  largest: ' + ', '.join(f'{lab[j]} {d[j]:+.2f}' for j in np.argsort(-np.abs(d))[:10]))
P('  sd ratio s1/s2 quantiles 5/50/95 ' + f'{np.percentile(sr,5):.2f}/{np.median(sr):.2f}/{np.percentile(sr,95):.2f}')
xm, _ = runs['dwns_mf_s1']; r2 = xa.std(0) / xm.std(0)
P('  flow/mf sd ratio quantiles 5/50/95 ' + f'{np.percentile(r2,5):.2f}/{np.median(r2):.2f}/{np.percentile(r2,95):.2f}; widest-vs-mf: ' + ', '.join(f'{lab[j]} {r2[j]:.2f}' for j in np.argsort(-r2)[:8]))
open(D + 'flow_kdiag.md', 'w').write('\n'.join(out) + '\n')
