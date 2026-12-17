"""Synthetic OUT-OF-RANGE map for 1902-1965 (user 2026-11-24): cells genuinely outside the possible settlement range, built
from the decade's documented edge (literature) and the decade's positive records, each with one buffer (default 150 km).

Inside the out-of-range (OOR) cell-years the fit's observations are REPLACED by a synthetic loss (laplace_fit_diag --oor):
range absences, early CBC count rows (by circle home cell) and specimen rows there are removed from the copies written here.

Rules (all distances cell-centre to cell-centre, ESRI:102003 metres):
  domain    land cells, 30-49 N, lon >= -105 (the eastward-containment question; western / Mexican native range untouched)
  in range  native seed (initpop_latent > 0) OR lon <= literature edge(lat, decade); the edge is MONOTONE (a decade keeps
            the widest edge documented so far; absence of documentation is not retreat)
  OOR       domain cell, year <= 1965, not within --buffer_km of the in-range set, not within --buffer_km of any positive
            record (specimen positive or early-CBC count > 0) in the same or previous decade, and not 1940-50 within
            --release_km of the release cells (the introduced state starts 1951; same rule as range_absence_final (R))

Literature edges (longitude limit by latitude band; added in the decade of the source):
  1900s  AOU 1910 3rd ed. p. 244: "east to the edge of the Plains (western Kansas and middle Texas)", "southeastern Wyoming"
         -> 37-40 N: -101.0; 30-34 N: -98.5 (middle Texas); 34-37 N: linear -98.5 -> -101.0; 40-42.5 N: -104.05 (SE Wyoming)
  1920s  Wilson Bull. 1920 note (search snippet only): breeding suspected, pine bluffs of western Kimball Co., NE -> 41-41.4 N: -103.4
  1930s  AOU 1931 4th ed. pp. 320-321: north to "northern Wyoming"; same eastern wording -> 40-45 N: -104.05
  1950s  Tordoff 1956 (Kansas): "southwestern Kansas ... east to Finney County" -> 37-38.5 N: -100.7
         Rapp et al. 1958 via Aldrich & Weske 1978: "western Nebraska" -> 40-43 N: -102.0 (Nebraska panhandle east edge)
  1960s  Sutton 1967 via Aldrich & Weske 1978: "western Oklahoma" -> 34.5-37 N: -99.5
Usage: oor_build.py --input INPUT_DIR --static grid_static.npz --raster cec_level1_54km.tif --range_absence RA.npz
       --specimens SPEC.npz --cbc CBC.npz --buffer_km 150 --out_dir DIR --tag oor150
"""
import argparse, json, os, pickle
import numpy as np


def edge_lon(lat, decade):
    """Monotone literature edge (degrees longitude; -inf = no extension beyond the seed) for one latitude and decade start."""
    e = -np.inf
    def upd(v):
        nonlocal e; e = max(e, v)
    if decade >= 1900:
        if 37 <= lat < 40: upd(-101.0)
        if 30 <= lat < 34: upd(-98.5)
        if 34 <= lat < 37: upd(-98.5 + (lat - 34.) / 3. * (-101.0 + 98.5))
        if 40 <= lat < 42.5: upd(-104.05)
    if decade >= 1920 and 41 <= lat < 41.4: upd(-103.4)
    if decade >= 1930 and 40 <= lat < 45: upd(-104.05)
    if decade >= 1950:
        if 37 <= lat < 38.5: upd(-100.7)
        if 40 <= lat < 43: upd(-102.0)
    if decade >= 1960 and 34.5 <= lat < 37: upd(-99.5)
    return e


def main():
    p = argparse.ArgumentParser()
    for k in ('input', 'static', 'raster', 'range_absence', 'specimens', 'cbc', 'out_dir', 'tag'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--buffer_km', type=float, default=150.); p.add_argument('--release_km', type=float, default=1000.)
    a = p.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    import rasterio
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    S = np.load(a.static); rows, cols, years = S['rows'], S['cols'], S['years'].astype(int)
    n, T = rows.size, years.size
    with rasterio.open(a.raster) as s:
        tf, crs = s.transform, s.crs
    xs, ys = np.array([tf * (c + .5, r + .5) for r, c in zip(rows, cols)]).T
    lon, lat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(xs, ys)
    XY = np.c_[xs, ys]; B = a.buffer_km * 1e3
    meta = pickle.load(open(os.path.join(a.input, 'metadata.pkl'), 'rb'))
    seed = np.asarray(meta['initpop_latent'])[rows, cols] > 0
    dom = (lat >= 30) & (lat <= 49) & (lon >= -105)
    # positives by year: specimen positive rows (all their tmask years) and early-CBC counts > 0 (circle home cell)
    pos_cells = {}   # year -> set(cell)
    sp = dict(np.load(a.specimens, allow_pickle=True))
    for i in np.flatnonzero(sp['pos'] > 0):
        for t in np.flatnonzero(sp['tmask'][i] > 0):
            pos_cells.setdefault(int(years[t]), set()).add(int(sp['cell'][i]))
    cb = dict(np.load(a.cbc, allow_pickle=True))
    home = cb['cbc_source_idx'][np.arange(cb['cbc_source_idx'].shape[0]), np.argmax(cb['cbc_w_local'], 1)]
    ct = cb['cbc_t'].astype(int); cyr = years[ct]
    for i in np.flatnonzero(cb['cbc_count'] > 0):
        pos_cells.setdefault(int(cyr[i]), set()).add(int(home[cb['cbc_circle'][i]]))
    rel = np.unique(np.asarray(meta['inv_locations']).reshape(-1, 2), axis=0) if 'inv_locations' in meta else np.zeros((0, 2), int)
    lk = S['lookup']; rel_cells = [int(lk[r, c]) for r, c in rel if lk[r, c] >= 0]
    near_rel = (cKDTree(XY[rel_cells]).query(XY)[0] <= a.release_km * 1e3) if rel_cells else np.zeros(n, bool)
    tree_all = cKDTree(XY)
    OOR = np.zeros((T, n), bool); summary = {}
    for dec in range(1900, 1970, 10):
        inr = seed | (lon <= np.array([edge_lon(la, dec) for la in lat]))
        d_in = cKDTree(XY[inr]).query(XY)[0]
        pc = sorted(set().union(*[pos_cells.get(y, set()) for y in range(dec - 10, dec + 10)]))
        d_pos = cKDTree(XY[pc]).query(XY)[0] if pc else np.full(n, np.inf)
        base = dom & ~seed & (d_in > B) & (d_pos > B)
        for t in np.flatnonzero((years >= max(dec, 1902)) & (years < dec + 10) & (years <= 1965)):
            OOR[t] = base & ~(near_rel & (years[t] >= 1940) & (years[t] <= 1950))
        summary[dec] = dict(in_range_cells=int(inr.sum()), positive_cells=len(pc), oor_cells=int(base.sum()))
    tt, cc = np.nonzero(OOR)
    np.savez_compressed(os.path.join(a.out_dir, f'{a.tag}_cells.npz'), t=tt, row=rows[cc], col=cols[cc], cell=cc,
                        w=np.ones(tt.size), buffer_km=a.buffer_km, lon=lon, lat=lat)
    # replace observations inside OOR cell-years
    ra = dict(np.load(a.range_absence))
    cell_of = lk[ra['row'], ra['col']]
    keep = ~OOR[ra['t'], cell_of]
    np.savez_compressed(os.path.join(a.out_dir, f'range_absence_{a.tag}.npz'), **{k: v[keep] for k, v in ra.items()})
    sp_drop = np.array([bool(np.all(OOR[np.flatnonzero(sp['tmask'][i] > 0), sp['cell'][i]])) and sp['w'][i] > 0
                        for i in range(sp['cell'].size)])
    assert not np.any(sp_drop & (sp['pos'] > 0)), 'a positive specimen row fell inside OOR'
    sp2 = dict(sp); sp2['w'] = np.where(sp_drop, 0., sp['w'])
    np.savez_compressed(os.path.join(a.out_dir, f'specimens_{a.tag}.npz'), **sp2)
    row_home = home[cb['cbc_circle']]
    cb_drop = (cyr <= 1965) & OOR[np.minimum(ct, T - 1), row_home]
    assert not np.any(cb_drop & (cb['cbc_count'] > 0)), 'a positive CBC row fell inside OOR'
    nrow = cb['cbc_circle'].size
    cb2 = {k: (v[~cb_drop] if (np.ndim(v) >= 1 and v.shape[0] == nrow) else v) for k, v in cb.items()}
    np.savez_compressed(os.path.join(a.out_dir, f'cbc_early_{a.tag}.npz'), **cb2)
    pocket = {f'({r},{c})': [int(y) for y in years[np.flatnonzero(OOR[:, lk[r, c]])]][:1] + [int(y) for y in years[np.flatnonzero(OOR[:, lk[r, c]])]][-1:]
              for r, c in ((30, 46), (31, 46), (30, 47), (30, 44), (31, 50))}
    print(json.dumps(dict(tag=a.tag, buffer_km=a.buffer_km, oor_cell_years=int(OOR.sum()), by_decade=summary,
                          range_absence_rows=[int(keep.size), int(keep.sum())], specimen_rows_zeroed=int(sp_drop.sum()),
                          cbc_rows_removed=int(cb_drop.sum()), cbc_rows_kept=int((~cb_drop).sum()),
                          pocket_first_last_oor_year=pocket), indent=1))


if __name__ == '__main__':
    main()
