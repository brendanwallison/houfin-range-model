# House Finch BANDING EFFORT per land cell-year, on the HYDE file's axes (years 1902-2025 x 4318 land cells, same rows/cols order).
# e[t, i] = number of banding events (event_type B, any age) mapped to land cell i (nearest centre, <= 60 km) in year t. Design only.
import numpy as np, pandas as pd, rasterio
from rasterio.warp import transform as crs_transform
from scipy.spatial import cKDTree
H = np.load('/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/mv/hyde_log1p_land.npz')
years, rows, cols = H['years'], H['rows'], H['cols']
with rasterio.open('/mnt/e/Datasets/houfin/grid54/ref_grid_54km.tif') as src:
    xs, ys = rasterio.transform.xy(src.transform, rows, cols); lo, la = crs_transform(src.crs, 'EPSG:4326', list(xs), list(ys))
lat, lon = np.asarray(la), np.asarray(lo); P = np.radians
X = np.c_[np.cos(P(lat)) * np.cos(P(lon)), np.cos(P(lat)) * np.sin(P(lon)), np.sin(P(lat))]
df = pd.read_csv('/mnt/e/Datasets/houfin/bbl/raw_2025/NABBP_2025_grp_37.csv', usecols=['event_type', 'event_year', 'lat_dd', 'lon_dd'], dtype=str)
for c in ('event_year', 'lat_dd', 'lon_dd'): df[c] = pd.to_numeric(df[c], errors='coerce')
B = df[df.event_type == 'B'].dropna()
q = np.c_[np.cos(P(B.lat_dd)) * np.cos(P(B.lon_dd)), np.cos(P(B.lat_dd)) * np.sin(P(B.lon_dd)), np.sin(P(B.lat_dd))]
d, i = cKDTree(X).query(q); km = 2 * 6371 * np.arcsin(np.clip(d / 2, 0, 1)); ok = (km <= 60) & B.event_year.between(years[0], years[-1]).values
e = np.zeros((years.size, lat.size)); np.add.at(e, (B.event_year.values[ok].astype(int) - years[0], i[ok]), 1.0)
nz = e[e > 0]
np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/SCR1125/banding_effort_land.npz', years=years, rows=rows, cols=cols, e=e.astype(np.float32),
         note='House Finch BBL banding events per land cell-year (event_type B, any age, nearest land centre <= 60 km); station_effort / patch_leff1127')
print('mapped', int(ok.sum()), 'of', len(B), '| cell-years with banding', nz.size, '| nonzero count median', float(np.median(nz)), 'quartiles', np.percentile(nz, [25, 75, 90]).round(1), '| max', nz.max())
