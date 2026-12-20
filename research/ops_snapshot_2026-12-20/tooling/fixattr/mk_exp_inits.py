"""12-17: converted starts for the exp-link arms (from init_fin2 = the FIN/FINAMP start). Each swapped rate keeps its
value at the typical cell (intercept' = log softplus(intercept)) and its local slope in the field (amplitude x
sigmoid(a)/softplus(a)), so the arm starts from the same fitted surface, not a shock."""
import numpy as np
E = '/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
z = dict(np.load(E + 'init_fin2_KAJR.npz'))
sp = lambda x: np.log1p(np.exp(x)); spi = lambda y: np.log(np.expm1(y)); sg = lambda x: 1 / (1 + np.exp(-x))
print('keys with trend/discrepancy:', [k for k in z if 'trend' in k or 'discrep' in k])
def conv(rates, pos):
    p = {k: np.array(v, copy=True) for k, v in z.items()}
    amp = sp(p['w_scale_raw'].astype(float))
    for name, col in rates:
        a = float(p[name]); amp[col] *= sg(a) / sp(a); p[name] = np.asarray(np.log(sp(a)), dtype=z[name].dtype)
        if name == 'alpha_k':
            for k in [k for k in p if 'k_trend' in k]: p[k] = p[k] * sg(a) / sp(a)
    if pos:
        p['w_scale_raw'] = np.log(amp).astype(z['w_scale_raw'].dtype)
        for k in ('disease_b_native_raw', 'n50_raw'): p[k] = np.log(sp(p[k].astype(float))).astype(z[k].dtype)
    else:
        p['w_scale_raw'] = spi(amp).astype(z['w_scale_raw'].dtype)
    return p
for tag, rates, pos in [('kx', [('alpha_k', 2)], False), ('fkx', [('alpha_k', 2), ('alpha_f', 1)], False),
                        ('allx', [('alpha_k', 2), ('alpha_f', 1)], True)]:
    p = conv(rates, pos); np.savez(E + f'init_{tag}_KAJR.npz', **p)
    print(tag, {k: np.round(np.ravel(p[k]), 3).tolist() for k in ('alpha_f', 'alpha_k', 'w_scale_raw', 'disease_b_native_raw', 'n50_raw')})
print('orig', {k: np.round(np.ravel(z[k]), 3).tolist() for k in ('alpha_f', 'alpha_k', 'w_scale_raw', 'disease_b_native_raw', 'n50_raw')})
