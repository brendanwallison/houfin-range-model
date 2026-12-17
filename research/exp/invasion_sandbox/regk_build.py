"""Build a REGION-KERNEL input dir (regk, 2026-11-11) from a _vlFA_nativeMX input (population_model.region_kernels).

The juvenile stack becomes 24 pieces: 12 western (4 wedges x 3 radial bands, the _vlF construction) then 12 eastern, each
with its own edge correction and Z_disp path features (integrate_paths, land_share_floor 1e-4 as the parent lineage); the
adult kernel becomes two (adult_fft_kernel = WEST, adult_fft_kernel_E = EAST), each with its edge correction. regk_mW (Ny, Nx)
= linear longitude ramp, 1 west of LON_W (100 W), 0 east of LON_E (95 W), cell centres from the reference raster.
regk_n_west = 12. Everything else is symlinked to the parent's real files; dispersal_spec is kept (not read at fit time).
Kernels: V&L-faithful 2-D area density exp(-(r/b)^a)/r, cell-integrated (tent, S = 31), normalised over the domain (build_vl).

Usage:
  regk_build.py PARENT OUT degenerate           both halves = the parent's stored stacks / adult kernel (identity test)
  regk_build.py PARENT OUT fitted --juvW a b --juvE a b --adW a b --adE a b
  regk_build.py PARENT - validate --juvE .468 24.937    rebuild the parent juvenile stack + 2 Z_disp years and compare
Env: CODE_ROOT_FLOOR (src/ whose integrate_paths accepts land_share_floor; the main checkout).
"""
import os, sys, json, time, pickle
import numpy as np
sys.path.insert(0, os.environ.get('CODE_ROOT_FLOOR', '/mnt/c/Dev/houfin-range-model'))
import jax.numpy as jnp
from jax.numpy.fft import fft2
from src.model.build_kernels import edge_correction_from_fft, toroidal_distance_grid
from src.model.build_path_features import integrate_paths

PARENT, OUT, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
LSF = 1e-4
LON_W, LON_E = -100.0, -95.0
REF = '/mnt/e/Datasets/houfin/grid54/ref_grid_54km.tif'
cell = 54.0


def arg2(name):
    i = sys.argv.index(name)
    return float(sys.argv[i + 1]), float(sys.argv[i + 2])


m = pickle.load(open(os.path.join(PARENT, 'metadata.pkl'), 'rb'))
Ny, Nx = int(m['Ny']), int(m['Nx']); T, NL, M = int(m['time']), int(m['N_land']), int(m['M'])
fk12 = np.asarray(m['juvenile_fft_kernel_stack']); K12, Ly, Lx = fk12.shape
assert K12 == 12, K12
stack12 = np.real(np.fft.ifft2(fk12)).astype(np.float64)
lr, lc = np.asarray(m['land_rows']), np.asarray(m['land_cols'])
land = np.asarray(m['land_mask']).astype(np.float64)
DSPEC = dict(m['dispersal_spec']); DISC = dict(m['kernel_discretization'])
SPL = [min(float(v), 1e9) for v in DSPEC['juvenile_radial_splits_km']]
steps = int(DSPEC.get('path_integration_steps', 20))
r_ = np.asarray(toroidal_distance_grid(Lx, Ly, cell), np.float64)
print('parent', PARENT, '| grid', (Ny, Nx), (Ly, Lx), '| T NL M', T, NL, M, '| splits', SPL, '| steps', steps, flush=True)


def vl_master(b, a, S=int(DISC['subsamples'])):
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


def wedges(master):
    y, x = np.meshgrid(np.arange(Ly), np.arange(Lx), indexing='ij')
    dx = np.where(x <= Lx // 2, x, x - Lx); dy = np.where(y <= Ly // 2, y, y - Ly)
    ang = np.arctan2(dy, dx)
    names, targets = ['to_NORTH', 'to_SOUTH', 'to_EAST', 'to_WEST'], [-np.pi / 2, np.pi / 2, 0.0, np.pi]
    half = 2 * np.pi / 4
    slope = 4.0 / (2.0 * cell)
    cdf = [np.ones_like(r_) if b <= 1e-6 else (np.zeros_like(r_) if b >= 1e9 else 1 / (1 + np.exp(-slope * (r_ - b)))) for b in SPL]
    out, labels = [], []
    for nm, tgt in zip(names, targets):
        diff = np.mod(ang - tgt + np.pi, 2 * np.pi) - np.pi
        w = 0.5 * (1 + np.cos(np.pi * np.clip(diff, -half, half) / half))
        w = np.where((dx == 0) & (dy == 0), 1.0 / 4, w)
        for i in range(len(SPL) - 1):
            out.append(master * w * (cdf[i] - cdf[i + 1])); labels.append(f'{nm}_{SPL[i]:.0f}-{min(SPL[i + 1], 99999):.0f}')
    return np.stack(out), labels


def edge_corr(k):
    padded = np.zeros((Ly, Lx)); padded[:Ny, :Nx] = land
    fl = fft2(jnp.asarray(padded))
    s = k.sum(); kn = k / s if s > 1e-12 else k
    return np.asarray(edge_correction_from_fft(fl, fft2(jnp.asarray(kn)), jnp.asarray(land > 0.5), Ny, Nx))


zg = np.memmap(os.path.join(PARENT, m['z_gathered_path']), dtype='float32', mode='r', shape=(T, NL, M))
zd12 = np.memmap(os.path.join(PARENT, m['z_disp_gathered_path']), dtype='float32', mode='r', shape=(T, NL, 12, M))


def zdisp_year(t, stack):
    Zg = np.zeros((Ny, Nx, M), np.float32); Zg[lr, lc] = zg[t]
    out = integrate_paths(jnp.asarray(Zg)[None], jnp.asarray(stack, jnp.float32), jnp.asarray(land, jnp.float32), steps=steps,
                          land_share_floor=LSF)
    return np.transpose(np.asarray(out[0])[lr, lc], (0, 2, 1))


def summ(k):
    k = k / k.sum(); mv = r_ > 0
    return dict(own_cell=float(k[0, 0]), leaver_mean_km=float((k[mv] * r_[mv]).sum() / k[mv].sum()), mean_km=float((k * r_).sum()),
                gt155=float(k[r_ > 155.36].sum()), gt483=float(k[r_ > 482.74].sum()))


def grid_lon():
    import rasterio
    from rasterio.warp import transform as crs_transform
    with rasterio.open(REF) as src:
        assert (src.height, src.width) == (Ny, Nx), (src.height, src.width)
        rr, cc = np.meshgrid(np.arange(Ny), np.arange(Nx), indexing='ij')
        xx, yy = rasterio.transform.xy(src.transform, rr.ravel(), cc.ravel(), offset='center')
        lon, _ = crs_transform(src.crs, 'EPSG:4326', list(np.asarray(xx)), list(np.asarray(yy)))
    return np.asarray(lon).reshape(Ny, Nx)


if MODE == 'validate':
    a, b = arg2('--juvE')
    st, lab = wedges(vl_master(b, a))
    print('VALIDATE stack: max |rebuilt - stored| =', float(np.abs(st - stack12).max()), '| stored max', float(stack12.max()),
          '| labels match', lab == [str(x) for x in m['juvenile_kernel_labels']])
    ec = np.stack([edge_corr(k) for k in st]); est = np.asarray(m['juvenile_edge_correction_stack'])
    print('VALIDATE edge: max |rebuilt - stored| on land =', float(np.abs(ec[:, land > 0.5] - est[:, land > 0.5]).max()))
    ad = np.real(np.fft.ifft2(np.asarray(m['adult_fft_kernel'])))
    ka = vl_master(76.893, .859)
    print('VALIDATE adult: max |rebuilt - stored| =', float(np.abs(ka - ad).max()), '| stored max', float(ad.max()),
          '| edge', float(np.abs(edge_corr(ka)[land > 0.5] - np.asarray(m['adult_edge_correction'])[land > 0.5]).max()))
    for t in (0, 60):
        z = zdisp_year(t, st); ref = np.asarray(zd12[t]); d = np.abs(z - ref)
        print(f'VALIDATE Z_disp year {t}: max abs {float(d.max()):.3e}, p99.9 rel {float(np.percentile(d / (np.abs(ref) + 1e-3), 99.9)):.2e}', flush=True)
    sys.exit(0)

lon = grid_lon()
mW = np.clip((LON_E - lon) / (LON_E - LON_W), 0.0, 1.0)
print('m_W on land: share 1 / 0 / between', float((mW[land > .5] == 1).mean()), float((mW[land > .5] == 0).mean()),
      float(((mW[land > .5] > 0) & (mW[land > .5] < 1)).mean()), flush=True)
os.makedirs(OUT, exist_ok=False)
for f in os.listdir(PARENT):
    if f in ('metadata.pkl', m['z_disp_gathered_path']):
        continue
    os.symlink(os.path.realpath(os.path.join(PARENT, f)), os.path.join(OUT, f))
zname = 'Z_disp_gathered_regk24.dat'
mm = np.memmap(os.path.join(OUT, zname), dtype='float32', mode='w+', shape=(T, NL, 24, M))
t0 = time.time()
info = dict(mode=MODE, parent=PARENT, lon_ramp=[LON_W, LON_E], land_share_floor=LSF, built=time.strftime('%Y-%m-%d %H:%M'))
if MODE == 'degenerate':
    stW = stE = stack12
    ecW = ecE = np.asarray(m['juvenile_edge_correction_stack'])
    akW = akE = np.real(np.fft.ifft2(np.asarray(m['adult_fft_kernel'])))
    aeW = aeE = np.asarray(m['adult_edge_correction'])
    for t in range(T):
        mm[t, :, :12] = zd12[t]; mm[t, :, 12:] = zd12[t]
    labels = [str(x) for x in m['juvenile_kernel_labels']]
    labels = ['W_' + x for x in labels] + ['E_' + x for x in labels]
    fkW = fkE = fk12
    fkA_W = fkA_E = np.asarray(m['adult_fft_kernel'])
else:
    pars = {k: arg2('--' + k) for k in ('juvW', 'juvE', 'adW', 'adE')}
    info['kernels'] = {k: dict(a=v[0], b_km=v[1]) for k, v in pars.items()}
    mJW, mJE = vl_master(pars['juvW'][1], pars['juvW'][0]), vl_master(pars['juvE'][1], pars['juvE'][0])
    akW, akE = vl_master(pars['adW'][1], pars['adW'][0]), vl_master(pars['adE'][1], pars['adE'][0])
    for nm, k in (('juvW', mJW), ('juvE', mJE), ('adW', akW), ('adE', akE)):
        info['kernels'][nm].update(summ(k)); print('KERNEL', nm, json.dumps(info['kernels'][nm]), flush=True)
    stW, lab = wedges(mJW); stE, _ = wedges(mJE)
    labels = ['W_' + x for x in lab] + ['E_' + x for x in lab]
    ecW = np.stack([edge_corr(k) for k in stW]); ecE = np.stack([edge_corr(k) for k in stE])
    aeW, aeE = edge_corr(akW).astype(np.float32), edge_corr(akE).astype(np.float32)
    fkW = np.asarray(fft2(jnp.asarray(stW))).astype(np.complex64); fkE = np.asarray(fft2(jnp.asarray(stE))).astype(np.complex64)
    fkA_W = np.asarray(fft2(jnp.asarray(akW))).astype(np.complex64); fkA_E = np.asarray(fft2(jnp.asarray(akE))).astype(np.complex64)
    for t in range(T):
        mm[t, :, :12] = zdisp_year(t, stW); mm[t, :, 12:] = zdisp_year(t, stE)
        if t % 20 == 0:
            print(f'year idx {t} done ({time.time() - t0:.0f} s)', flush=True)
mm.flush(); del mm
m2 = dict(m)
m2.update(K=24, juvenile_fft_kernel_stack=np.concatenate([fkW, fkE]).astype(np.complex64),
          juvenile_edge_correction_stack=np.concatenate([ecW, ecE]).astype(np.asarray(m['juvenile_edge_correction_stack']).dtype),
          juvenile_kernel_labels=labels, z_disp_gathered_path=zname,
          adult_fft_kernel=np.asarray(fkA_W).astype(np.asarray(m['adult_fft_kernel']).dtype),
          adult_edge_correction=np.asarray(aeW).astype(np.asarray(m['adult_edge_correction']).dtype),
          adult_fft_kernel_E=np.asarray(fkA_E).astype(np.asarray(m['adult_fft_kernel']).dtype),
          adult_edge_correction_E=np.asarray(aeE).astype(np.asarray(m['adult_edge_correction']).dtype),
          regk_mW=mW.astype(np.float64), regk_n_west=12, regk_info=info)
# own-cell mass of the western juvenile master on land (for the nu rule) -- median over native-range land cells
kW = np.real(np.fft.ifft2(np.concatenate([fkW]))).sum(0); kW = kW / kW.sum()
ecm = np.real(np.fft.ifft2(fkW)).sum((1, 2))   # piece masses
k0_land = kW[0, 0] / np.maximum(np.einsum('k,kyx->yx', ecm / ecm.sum(), ecW), 1e-6)
ip = np.asarray(m['initpop_latent']); nat = (ip > 0) & (land > .5)
info['juvW_own_cell'] = float(kW[0, 0]); info['juvW_own_cell_landnorm_native_median'] = float(np.median(k0_land[nat]))
info['nu_rule_raw'] = 1 - .145 / (1 - info['juvW_own_cell'])
m2['regk_info'] = info
pickle.dump(m2, open(os.path.join(OUT, 'metadata.pkl'), 'wb'))
json.dump(info, open(os.path.join(OUT, 'REGK_INFO.json'), 'w'), indent=1)
print('INFO', json.dumps({k: v for k, v in info.items() if k != 'kernels'}))
print('DONE', OUT, f'{time.time() - t0:.0f} s')
