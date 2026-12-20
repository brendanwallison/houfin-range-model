"""localize_routes.py ref=params.npz fit=params.npz: change in the route-effect penalty .5 eps^2 (observer_route_eps, whitened)
per route, summed by the route's CEC Level I ecoregion (route location = its BBS rows' modal cell) and by the route's first year
era; also the mean shift of eps (sign = where the routes absorb a level change)."""
import os, sys
from pathlib import Path
import numpy as np, rasterio
sys.path.insert(0, str(Path(os.environ['TAKEOVER_CODE_ROOT']) / 'research' / 'exp'))
from harness import Sandbox
sb = Sandbox(os.environ['SBX_REFINED'])
ok = np.asarray(sb.obs_ok); idx = np.asarray(sb.data['obs_obsroute_idx'])[ok]
r, c = np.asarray(sb.data['obs_rows'])[ok], np.asarray(sb.data['obs_cols'])[ok]
yr = np.asarray(sb.years)[np.asarray(sb.data['obs_time_indices'])][ok].astype(int)
with rasterio.open('/work/07980/bwa386/ls6/houfin/processed/grid54/regions/cec_level1_54km.tif') as s_:
    E1 = s_.read(1)
eco_row = E1[r, c]
(l0, p0), (l1, p1) = [a.split('=', 1) for a in sys.argv[1:3]]
e0 = np.asarray(np.load(p0)['observer_route_eps'], float); e1 = np.asarray(np.load(p1)['observer_route_eps'], float)
nR = e0.size; reco = np.full(nR, -1); ryr = np.full(nR, 9999)
v = idx >= 0
for i, ec, y in zip(idx[v], eco_row[v], yr[v]):
    if reco[i] < 0: reco[i] = ec
    ryr[i] = min(ryr[i], y)
d = .5 * (e1 ** 2 - e0 ** 2)
REG = {9: 'Great Plains', 8: 'E Temperate Forests', 10: 'N American Deserts', 6: 'NW Forested Mtns', 13: 'S Semiarid Highlands',
       12: 'Temperate Sierras', 11: 'Mediterranean Calif', 7: 'Marine W Coast'}
print(f'{l1} - {l0}: route-effect penalty .5 eps^2 total {d.sum():+.1f} over {nR} routes (eps sd {e0.std():.3f} -> {e1.std():.3f})')
for code, nm in REG.items():
    m = reco == code
    if m.any():
        print(f'  {nm:22s} routes {m.sum():5d}  penalty {d[m].sum():+8.1f}   mean eps {e0[m].mean():+.3f} -> {e1[m].mean():+.3f}   '
              f'first year <1994 {d[m & (ryr < 1994)].sum():+7.1f} / >=1994 {d[m & (ryr >= 1994)].sum():+7.1f}')
m = ~np.isin(reco, list(REG)); print(f'  other / unseen          routes {m.sum():5d}  penalty {d[m].sum():+8.1f}')
