"""Native-viability regions by CEC Level I ecoregion (2026-11-10, Audit 6 item 5; ecoregion rule, never lon boxes).

laplace_fit --native_viable takes an npz of land-cell indices by region; the penalty acts when a region's mean log 1902
potential lambda falls below 0 (the 1902 seed assumes the native range at capacity). The 11-08 file
native_viable_cells.npz (builder not preserved; reconstructed here exactly: every region cell is a pre-1940 positive
specimen cell) used mex = 88 Mexican positive cells and us = the US positive cells WEST OF 103W (257, incl. 15 Great
Plains cells). Rebuilt: mex unchanged; us = US positive specimen cells in the WESTERN CEC Level I ecoregions
6 NW Forested Mountains, 7 Marine West Coast Forest, 10 N American Deserts, 11 Mediterranean California,
12 S Semiarid Highlands, 13 Temperate Sierras (the 'West' set used elsewhere in the project). Great Plains (9) and
Eastern Temperate Forests (8) are excluded: the constraint encodes 'the historical native range is viable in 1902'
and must not reach the Great Plains, whose early habitat (the trough) is a quantity the model estimates.
Usage: native_viable_eco.py --old native_viable_cells.npz --specimens cache.npz --input INPUT_DIR --out NPZ
"""
import argparse, collections, json, os, pickle
import numpy as np

WEST = (6, 7, 10, 11, 12, 13)


def main():
    p = argparse.ArgumentParser()
    for k in ('old', 'specimens', 'input', 'out'):
        p.add_argument('--' + k, required=True)
    a = p.parse_args(); assert not os.path.exists(a.out)
    import rasterio
    from rasterio.warp import transform
    m = pickle.load(open(f'{a.input}/metadata.pkl', 'rb')); lr, lc = np.asarray(m['land_rows']), np.asarray(m['land_cols'])
    with rasterio.open('/mnt/e/Datasets/houfin/grid54/regions/cec_level1_54km.tif') as s:
        eco = np.asarray(s.read(1))[lr, lc].astype(int)
    with rasterio.open('/work/07980/bwa386/ls6/houfin/processed/grid54/ref_grid_54km.tif') as s:
        xx, yy = rasterio.transform.xy(s.transform, lr, lc); lon, la = map(np.asarray, transform(s.crs, 'EPSG:4326', xx, yy))
    old = np.load(a.old); zs = np.load(a.specimens)
    pc = np.unique(zs['cell'][zs['pos'] > 0])
    us_all = np.setdiff1d(pc, old['mex'])
    # reconstruction check of the old file
    rec_us = us_all[lon[us_all] <= -103.0 + 1e-9]
    assert np.isin(old['mex'], pc).all() and np.array_equal(np.sort(rec_us), np.sort(old['us'])), 'old file not reproduced'
    us = np.sort(us_all[np.isin(eco[us_all], WEST)]).astype(np.int32)
    np.savez(a.out, mex=np.asarray(old['mex']).astype(np.int32), us=us)
    names = json.load(open('/mnt/e/Datasets/houfin/grid54/regions/cec_level1_54km.json'))['classes']
    rep = dict(mex=int(old['mex'].size), us_old=int(old['us'].size), us_new=int(us.size),
               removed=[dict(cell=int(c), lon=round(float(lon[c]), 2), lat=round(float(la[c]), 2), eco=names[str(eco[c])]) for c in np.setdiff1d(old['us'], us)],
               added=[dict(cell=int(c), lon=round(float(lon[c]), 2), lat=round(float(la[c]), 2), eco=names[str(eco[c])]) for c in np.setdiff1d(us, old['us'])],
               us_new_by_eco=dict(collections.Counter(names[str(e)] for e in eco[us])), west_codes=WEST)
    json.dump(rep, open(a.out.replace('.npz', '.json'), 'w'), indent=1); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
