"""Where were viable Plains cells by decade, and were they connected to occupied range? CAND2 MAP cache."""
import numpy as np
from scipy import ndimage
base = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
z = np.load(base + 'MAP.npz', allow_pickle=True); m = np.load(base + 'meta.npz', allow_pickle=True)
yrs = m['years']; lam = z['lam']; Na = z['Na']; l1 = m['l1']; rows = m['rows']; cols = m['cols']; lon = m['lon']
# check lam is potential growth
e = (yrs >= 1902) & (yrs <= 1950)
print('lam era mean vs lampot 1902-50, max abs diff:', np.nanmax(np.abs(lam[e].mean(0) - z['lampot_1902_1950'])))
print('l1 codes:', np.unique(l1))
GP = 9; ETF = 8
H, W = m['shape']
for d0 in [1900, 1920, 1940, 1950, 1960, 1970, 1980, 1990, 2010]:
    s = (yrs >= max(d0, 1902)) & (yrs <= d0 + 9)
    lp = lam[s].mean(0); den = Na[s].mean(0)
    occ = (np.asarray(z['mated'], float)[s] >= .5).mean(0) >= .5   # 12-09 user rule: A(B) >= .5 in >= half the decade's years (was den >= 1e-4 x max)
    viable = lp > 1
    gp = l1 == GP
    v_gp = viable & gp
    # connected components of viable cells (8-neighbour) on the grid
    grid = np.zeros((H, W), bool); grid[rows[viable], cols[viable]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    cl = lab[rows, cols]
    west_occ_src = viable & occ & (l1 != GP) & (l1 != ETF) & (lon < -100)
    west_labels = set(cl[west_occ_src]) - {0}
    v_gp_linked_west = v_gp & np.isin(cl, list(west_labels))
    # distance (cells) from viable unoccupied GP cells to nearest occupied cell
    occgrid = np.zeros((H, W), bool); occgrid[rows[occ], cols[occ]] = True
    dist = ndimage.distance_transform_edt(~occgrid)[rows, cols]
    vu = v_gp & ~occ
    print(f"{d0}s GP: viable {v_gp.sum()/gp.sum():.2f} of land; viable occupied {(v_gp&occ).sum()/max(v_gp.sum(),1):.2f}; "
          f"viable linked (8-nbr chain) to occupied western viable cells {v_gp_linked_west.sum()/max(v_gp.sum(),1):.2f}; "
          f"viable-unoccupied n={vu.sum()} median km to nearest occupied {np.median(dist[vu])*54 if vu.any() else float('nan'):.0f}; "
          f"median lon viable {np.median(lon[v_gp]) if v_gp.any() else float('nan'):.1f} occupied {np.median(lon[gp&occ]):.1f}; "
          f"viable east of 97W {(v_gp & (lon > -97)).sum()/max(v_gp.sum(),1):.2f}")
