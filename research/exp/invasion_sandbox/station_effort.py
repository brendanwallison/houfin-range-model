# Station-detection prior from BANDING EFFORT (design side only; no encounter outcomes used).
# Effort E[c, y] = House Finch banding events (event_type B, any age) in 54-km cell c, year y.
# Birds at risk = natal bandings (age L/HY, Apr-Sep, as the natal records' filter). For each natal banding at (c, t) over the
# recapture window y = t+1..t+W: home = E[c, y]; away = kernel-weighted mean of E[d, y] over cells d != c
# (radial kernel k(r) ~ exp(-(r/b)^a)/r area density, juvenile, several means). delta = log(home / away), aggregated over birds.
import pickle, sys, numpy as np, pandas as pd
CSV = '/mnt/e/Datasets/houfin/bbl/raw_2025/NABBP_2025_grp_37.csv'
META = '/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1/metadata.pkl'
m = pickle.load(open(META, 'rb'))
import rasterio
from rasterio.warp import transform as crs_transform
REF = '/mnt/e/Datasets/houfin/grid54/ref_grid_54km.tif'
lr, lc = np.asarray(m['land_rows']).ravel(), np.asarray(m['land_cols']).ravel()
with rasterio.open(REF) as src:
    xs, ys = rasterio.transform.xy(src.transform, lr, lc)
    lon_, lat_ = crs_transform(src.crs, 'EPSG:4326', list(xs), list(ys))
lat, lon = np.asarray(lat_, float), np.asarray(lon_, float)
print('cells', lat.size)
df = pd.read_csv(CSV, usecols=['event_type', 'event_month', 'event_year', 'lat_dd', 'lon_dd', 'age_code'], dtype=str)
for c in ('event_month', 'event_year', 'lat_dd', 'lon_dd'): df[c] = pd.to_numeric(df[c], errors='coerce')
B = df[(df.event_type == 'B')].dropna(subset=['event_year', 'lat_dd', 'lon_dd'])
R = 6371.0; P = np.radians
X = np.c_[np.cos(P(lat)) * np.cos(P(lon)), np.cos(P(lat)) * np.sin(P(lon)), np.sin(P(lat))]
from scipy.spatial import cKDTree
tr = cKDTree(X)
def cell(la, lo):
    q = np.c_[np.cos(P(la)) * np.cos(P(lo)), np.cos(P(la)) * np.sin(P(lo)), np.sin(P(la))]
    d, i = tr.query(q); km = 2 * R * np.arcsin(np.clip(d / 2, 0, 1)); return np.where(km <= 60, i, -1)
B = B.assign(c=cell(B.lat_dd.values, B.lon_dd.values)); B = B[B.c >= 0]
y0, y1 = 1960, 2025; Y = np.arange(y0, y1 + 1)
E = np.zeros((lat.size, Y.size)); np.add.at(E, (B.c.values, (B.event_year.values - y0).astype(int)), 1.0)
N = B[B.age_code.isin(['2', '4']) & B.event_month.between(4, 9)]
at = N.groupby(['c', 'event_year']).size()
print('banding events', len(B), 'natal bandings', len(N), 'cells with any banding', int((E.sum(1) > 0).sum()))
# distances from each at-risk cell
cs = np.unique(at.index.get_level_values(0).values)
D = 2 * R * np.arcsin(np.clip(np.linalg.norm(X[cs][:, None, :] - X[None, :, :], axis=2) / 2, 0, 1))   # (ncs, ncell) km
W = 3
rows = []
for a, label_b in ((0.468, None),):
    pass
for mean_km in (60, 120, 240):
    a = 0.468; from scipy.special import gamma as G; b = mean_km * G(1 / a) / G(2 / a)   # radial density a/(b G(1/a)) exp(-(r/b)^a): mean = b G(2/a)/G(1/a)
    K = np.exp(-(np.maximum(D, 27.0) / b) ** a) / np.maximum(D, 27.0)             # area density per cell (cell area equal)
    K[D < 1.0] = 0.0                                                              # exclude home
    K /= K.sum(1, keepdims=True)
    hs, aw, wt = [], [], []
    for (c, t), n in at.items():
        j = np.searchsorted(cs, c); ti = int(t) - y0
        yy = np.arange(ti + 1, min(ti + W, Y.size - 1) + 1)
        if yy.size == 0: continue
        h = E[c, yy].mean(); w_ = (K[j] @ E[:, yy]).mean()
        hs.append(h); aw.append(w_); wt.append(n)
    hs, aw, wt = map(np.asarray, (hs, aw, wt))
    agg = np.log((wt * hs).sum() / (wt * aw).sum())
    pos = aw > 0; per = np.log(np.maximum(hs[pos], 1e-9) / aw[pos])
    q = lambda v, w, p: float(np.interp(p, np.cumsum(w[np.argsort(v)]) / w.sum(), np.sort(v)))
    rows.append((mean_km, agg, q(per, wt[pos], .5), q(per, wt[pos], .1), q(per, wt[pos], .9), float((hs == 0).mean()), float((aw == 0).mean())))
print('kernel_mean_km | delta(aggregate ratio of means) x | bird-weighted per-cell-year delta median [10%, 90%] | share home effort 0 | share away effort 0')
for r in rows: print(f"{r[0]:5d} | {r[1]:.2f} x{np.exp(r[1]):.1f} | {r[2]:.2f} [{r[3]:.2f}, {r[4]:.2f}] (x{np.exp(r[2]):.1f} [x{np.exp(r[3]):.1f}, x{np.exp(r[4]):.1f}]) | {r[5]:.2f} | {r[6]:.2f}")
