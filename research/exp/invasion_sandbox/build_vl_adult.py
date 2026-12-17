"""Build the V&L-faithful ADULT kernel input dir ("_vlFA") from a "_vlF" input dir (2026-11-10, Audit 6 item 1).

Veit & Lewis 1996 (p. 10, eq. 17) fitted K(r) ~ exp(-(r/b)^a) as a density of DISTANCE (1-D): adults a_A = 0.859,
b_A = 76.893 km, mean M_A = b G(2/a)/G(1/a) = 98.29 km (p. 11). The inherited adult kernel used that shape as a 2-D AREA
density exp(-(r/b')^a) with b' set from adult_mdd_km = 100 (radial_kernel_grid), i.e. the same 1-D -> 2-D error already
fixed for the juvenile kernel by build_vl.py. The 2-D area density whose distance distribution is V&L's is
k(r) = f(r) / (2 pi r) ~ exp(-(r/b)^a) / r; it is cell-integrated exactly as build_vl.vl_master (tent sub-offsets,
S = kernel_discretization.subsamples) with the integrable 1/r singularity regularised at the sub-cell scale.

Only metadata['adult_fft_kernel'] and metadata['adult_edge_correction'] change (no path feature depends on the adult
kernel: Z_disp is built from the juvenile stack only -- model_inputs.py strips the adult keys from its path-feature check);
an 'adult_kernel' provenance dict is added. Everything else is symlinked to the parent's real files.
Validation first: the parent's stored adult kernel + edge correction are rebuilt from dispersal_spec (area form, mdd 100).
Usage: build_vl_adult.py IN_DIR OUT_DIR [--validate-only] [--b 76.893] [--a 0.859]
"""
import os, sys, pickle, json, time
import numpy as np
from scipy.special import gammainc, gamma as G
from scipy.optimize import brentq
sys.path.insert(0, os.environ['TAKEOVER_CODE_ROOT'])
import jax.numpy as jnp
from jax.numpy.fft import fft2
from src.model.build_kernels import edge_correction_from_fft, toroidal_distance_grid, radial_kernel_grid

IN, OUT = sys.argv[1], sys.argv[2]
A_ = float(sys.argv[sys.argv.index('--a') + 1]) if '--a' in sys.argv else 0.859
B_ = float(sys.argv[sys.argv.index('--b') + 1]) if '--b' in sys.argv else 76.893
VALIDATE_ONLY = '--validate-only' in sys.argv
m = pickle.load(open(os.path.join(IN, 'metadata.pkl'), 'rb'))
Ny, Nx = int(m['Ny']), int(m['Nx']); Lx, Ly = 2 * Nx - 1, 2 * Ny - 1; cell = 54.0
land = np.asarray(m['land_mask']).astype(np.float64)
DSPEC = dict(m['dispersal_spec']); DISC = dict(m['kernel_discretization'])
old = np.real(np.fft.ifft2(np.asarray(m['adult_fft_kernel']))).astype(np.float64)
r_ = np.asarray(toroidal_distance_grid(Lx, Ly, cell), np.float64)

# ---- validation: rebuild the stored (area-form) adult kernel and its edge correction ----
reb = np.asarray(radial_kernel_grid(Lx, Ly, cell, DSPEC['adult_mdd_km'], DSPEC['adult_shape'], DISC), np.float64)
print('VALIDATE adult kernel: max |rebuilt - stored| =', float(np.abs(reb - old).max()), '| stored max', float(old.max()),
      '| spec', DSPEC['adult_mdd_km'], DSPEC['adult_shape'], DISC)


def edge_corr(k):
    padded = np.zeros((Ly, Lx)); padded[:Ny, :Nx] = land
    kn = k / k.sum()
    return np.asarray(edge_correction_from_fft(fft2(jnp.asarray(padded)), fft2(jnp.asarray(kn)), jnp.asarray(land > 0.5), Ny, Nx))


ec_old = edge_corr(reb)
st = np.asarray(m['adult_edge_correction'])
print('VALIDATE adult edge corr: max |rebuilt - stored| on land =', float(np.abs(ec_old[land > 0.5] - st[land > 0.5]).max()),
      '| stored dtype', st.dtype)


def vl_master(b, a, S=int(DISC['subsamples'])):   # identical construction to build_vl.vl_master
    x = np.concatenate([np.arange(Lx // 2 + 1), -np.arange(Lx // 2, 0, -1)]).astype(np.float64)
    y = np.concatenate([np.arange(Ly // 2 + 1), -np.arange(Ly // 2, 0, -1)]).astype(np.float64)
    ks = np.arange(-(S - 1), S); sub = ks / S; wts = (S - np.abs(ks)) / float(S * S)
    rmin = cell / (2.0 * S)
    k = np.zeros((Ly, Lx))
    for oy, wy in zip(sub, wts):
        dy2 = (y + oy)[:, None] ** 2
        for ox, wx in zip(sub, wts):
            r = np.sqrt(dy2 + ((x + ox)[None, :]) ** 2) * cell
            k += wy * wx * np.exp(-(r / b) ** a) / np.maximum(r, rmin)
    return k / k.sum()


def summ(k, name):
    o = np.argsort(r_.ravel()); cm = np.cumsum(k.ravel()[o]); med = r_.ravel()[o][np.searchsorted(cm, .5)]
    return dict(kernel=name, own_cell=float(k[0, 0]), centre_dist_le54=float(k[r_ <= 54.01].sum()), mean_km=float((k * r_).sum()),
                median_centre_km=float(med), gt155=float(k[r_ > 155].sum()), gt483=float(k[r_ > 483].sum()))


cdf = lambda r: gammainc(1 / A_, (r / B_) ** A_)   # V&L 1-D distance CDF (generalised gamma)
vl = dict(P_le27=float(cdf(27.)), P_le54=float(cdf(54.)), median_km=float(brentq(lambda r: cdf(r) - .5, 1, 1000)),
          mean_km=float(B_ * G(2 / A_) / G(1 / A_)), P_gt155=float(1 - cdf(155.)), P_gt483=float(1 - cdf(483.)))
print('V&L continuous 1-D distance distribution (a, b =', A_, B_, '):', json.dumps({k: round(v, 4) for k, v in vl.items()}))
new = vl_master(B_, A_)
# Monte-Carlo distance distribution of the discretised kernel: source uniform in a cell, destination uniform in the target cell
rng = np.random.default_rng(0); n = 400000
pick = rng.choice(new.size, n, p=new.ravel() / new.sum()); iy, ix = np.unravel_index(pick, new.shape)
dx = np.where(ix <= Lx // 2, ix, ix - Lx) + rng.uniform(-.5, .5, n) - rng.uniform(-.5, .5, n)
dy = np.where(iy <= Ly // 2, iy, iy - Ly) + rng.uniform(-.5, .5, n) - rng.uniform(-.5, .5, n)
d_mc = np.hypot(dx, dy) * cell
mc = dict(P_le27=float((d_mc <= 27).mean()), P_le54=float((d_mc <= 54).mean()), median_km=float(np.median(d_mc)), mean_km=float(d_mc.mean()))
print('NEW discretised kernel, MC point-to-point distances (approx; cell-uniform endpoints blur sub-cell distances):', json.dumps({k: round(v, 4) for k, v in mc.items()}))
for s_ in (summ(old, 'stored area form exp(-(r/b\')^a)'), summ(new, f'V&L faithful exp(-(r/{B_})^{A_})/r')):
    print('KERNEL', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s_.items()}))
if VALIDATE_ONLY:
    sys.exit(0)

ec_new = edge_corr(new).astype(st.dtype)
print('new edge corr on land: min', float(ec_new[land > 0.5].min()), 'median', float(np.median(ec_new[land > 0.5])),
      '| old min', float(st[land > 0.5].min()), 'median', float(np.median(st[land > 0.5])))
os.makedirs(OUT, exist_ok=False)
for f in os.listdir(IN):
    if f == 'metadata.pkl':
        continue
    os.symlink(os.path.realpath(os.path.join(IN, f)), os.path.join(OUT, f))
m2 = dict(m)
m2['adult_fft_kernel'] = np.asarray(fft2(jnp.asarray(new))).astype(np.asarray(m['adult_fft_kernel']).dtype)
m2['adult_edge_correction'] = ec_new
m2['adult_kernel'] = dict(form='V&L faithful: 2-D area density exp(-(r/b)^a)/r (V&L 1996 eq. 17 is a 1-D distance density)',
                          vl_a=A_, vl_b_km=B_, vl_1d_mean_km=vl['mean_km'], discretization=DISC, rmin_km=cell / (2.0 * DISC['subsamples']),
                          replaces='area form exp(-(r/b\')^a) from dispersal_spec adult_mdd_km 100 / adult_shape .859 (radial_kernel_grid)',
                          note='dispersal_spec adult_* keys kept unchanged: they are not read at fit time (the fit reads adult_fft_kernel); '
                               'adult_mdd_km 100 = V&L 1-D mean 98.29 rounded', parent=IN, built=time.strftime('%Y-%m-%d %H:%M'))
pickle.dump(m2, open(os.path.join(OUT, 'metadata.pkl'), 'wb'))
json.dump(dict(m2['adult_kernel'], vl_continuous=vl, discretised_mc=mc, summary_old=summ(old, 'old'), summary_new=summ(new, 'new')),
          open(os.path.join(OUT, 'ADULT_KERNEL_VL.json'), 'w'), indent=1)
print('DONE', OUT)
