"""Final range-absence set for laplace_fit.py --range_absence (2026-11-10, user "Fix them now"; Audits 1, 4, 6).

START: range_absence_halo400_nativeMX_pzfull.npz (143,010 cell-years), i.e.
  - 1902-39: the full pseudo-zero footprint (range_absence_build.py rule (1) + the 68,704 pseudo-zero BBS cell-years that
    --drop_pseudozeros removes from the BBS term, moved here on 2026-11-09);
  - 1940-65: footprint cells outside the introduced eastern envelope (range_absence_build.py rule (2): cells > 330 km from
    the local-support cells of eastern CBC positives, accumulated);
  - 400 km halo additions (range_absence_tight.py, east of 106W), minus Mexican rows within 400 km of the nativeMX hull.
Weight 1 per cell-year; cost in laplace_fit is the NB2 zero-count term. This script only REMOVES cell-years (no rule
below can add one: every distance below is to a superset of the seeds the inherited builders used), by four rules:
  (H) HALO vs the CURRENT native seed: drop cells within --halo_km (400) km of ANY seeded cell of the input's
      initpop_latent (> 0). range_absence_tight.py measured the halo only from seeded cells west of 100W, and the nativeMX
      seed added the Mexican hull, so 49 E Texas / Oklahoma cells sat 216-400 km from the seed (Audit 1 F5 / Audit 4 F2).
  (C) CBC CONTRADICTIONS: drop cell-years within --cbc_km (330) km of the local-support cells (w_local > 0) of ANY CBC
      circle with a positive count IN THAT YEAR (all rows incl. holdout-flagged ones, as the fit scores them with
      --cbc_include_holdout), from the CBC file the fit uses. The inherited envelope exempted only eastern positives
      (east of 85W, lat >= 33N), leaving 4 positive circle-years (NE 1955/57, SD 1963, TX 1965) inside absences (Audit 1 F3).
      Same 330 km and the same cell-to-cell projected distance as range_absence_build.py.
  (R) RELEASE AREA 1940-50: drop 1940-50 cell-years within --release_km (1000) km of the release cell. The introduced
      state starts in 1951, so these cost ~0, but they assert absence where Long Island CBCs counted 35-104 birds
      (Audit 4 F3). The same envelope cuts the 1940-50 CBC rows (prepare_cbc_early_east.py --cut release_km).
  (S) SPECIMEN SUPERSEDES: drop cell-years that the effort-aware specimen term already scores. Mapping (explicit): a
      specimen cache row i (cell c_i, decade d_i) with w_i > 0 scores the decade-mean density sum_t tmask[i, t] N(t, c_i);
      every model year t with tmask[i, t] > 0 in cell c_i is "specimen-scored" (decade 0 = 1880-1901 -> 1902 only;
      1902-09 -> 1902-09; ...; 1930-40 -> 1930-40). Assumed absences there are dropped, positive or zero specimen row
      alike: the measurement replaces the assumption and avoids scoring the same cell-years twice (Audit 1 F2).
Counts are reported sequentially (H, C, R, S) and marginally (each rule alone).
Usage: range_absence_final.py --input INPUT_DIR --base pzfull.npz --cbc cbc_early.npz --specimens cache.npz --out NPZ
"""
import argparse, json, os, pickle
import numpy as np


def main():
    p = argparse.ArgumentParser()
    for k in ('input', 'base', 'cbc', 'specimens', 'out'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--halo_km', type=float, default=400.); p.add_argument('--cbc_km', type=float, default=330.)
    p.add_argument('--release_km', type=float, default=1000.)
    a = p.parse_args()
    assert not os.path.exists(a.out), a.out
    import rasterio
    from rasterio.warp import transform
    m = pickle.load(open(f'{a.input}/metadata.pkl', 'rb'))
    yrs = np.asarray(m['years']).astype(int); lr, lc = np.asarray(m['land_rows']), np.asarray(m['land_cols']); NL = len(lr)
    lut = -np.ones((int(m['Ny']), int(m['Nx'])), int); lut[lr, lc] = np.arange(NL)
    with rasterio.open('/work/07980/bwa386/ls6/houfin/processed/grid54/ref_grid_54km.tif') as s:
        xx, yy = rasterio.transform.xy(s.transform, lr, lc); lon, la = map(np.asarray, transform(s.crs, 'EPSG:4326', xx, yy))
    xy = np.c_[np.asarray(xx), np.asarray(yy)] / 1e3

    def dmin(cells, seeds):
        if len(seeds) == 0:
            return np.full(len(cells), np.inf)
        return np.sqrt(((xy[cells, None, :] - xy[seeds][None, :, :]) ** 2).sum(-1)).min(1)

    b = np.load(a.base); t, c, w = np.asarray(b['t']), lut[b['row'], b['col']], np.asarray(b['w'], float)
    assert (c >= 0).all() and not len(set(zip(t.tolist(), c.tolist()))) < len(t), 'off-land or duplicate base rows'
    n0 = len(t)
    # (H)
    ip = np.asarray(m['initpop_latent']); ip = ip[lr, lc] if ip.ndim == 2 else ip
    seed = np.flatnonzero(ip > 0)
    dseed = dmin(np.arange(NL), seed)
    H = dseed[c] <= a.halo_km
    # (C)
    zc = np.load(a.cbc); cy = yrs[zc['cbc_t']]; src = zc['cbc_source_idx']; wl = zc['cbc_w_local']
    C = np.zeros(n0, bool); cbc_hits = []
    for yv in np.unique(t):
        rows = np.flatnonzero((zc['cbc_t'] == yv) & (zc['cbc_count'] > 0))
        if not len(rows):
            continue
        sd = sorted({int(s_) for j in rows for s_, w_ in zip(src[zc['cbc_circle'][j]], wl[zc['cbc_circle'][j]]) if s_ >= 0 and w_ > 0})
        sel = np.flatnonzero(t == yv)
        hit = dmin(c[sel], np.asarray(sd)) <= a.cbc_km
        C[sel[hit]] = True
        if hit.any():
            cbc_hits.append(dict(year=int(yrs[yv]), cell_years=int(hit.sum())))
    # (R)
    il = np.asarray(m['inv_locations']); rel = lut[il[:, 0], il[:, 1]]; rel = rel[rel >= 0]
    drel = dmin(np.arange(NL), rel)
    R = (yrs[t] >= 1940) & (yrs[t] <= 1950) & (drel[c] <= a.release_km)
    # (S)
    zs = np.load(a.specimens); use = np.flatnonzero(zs['w'] > 0)
    scored = set()
    for i in use:
        for tt in np.flatnonzero(zs['tmask'][i] > 0):
            scored.add((int(tt), int(zs['cell'][i])))
    S = np.array([(int(ti), int(ci)) in scored for ti, ci in zip(t, c)])
    Spos = np.zeros(n0, bool)
    pos_scored = {(int(tt), int(zs['cell'][i])) for i in use if zs['pos'][i] > 0 for tt in np.flatnonzero(zs['tmask'][i] > 0)}
    Spos = np.array([(int(ti), int(ci)) in pos_scored for ti, ci in zip(t, c)])
    drop = H | C | R | S
    rep = dict(base=n0, base_file=a.base, cbc_file=a.cbc, specimen_file=a.specimens, input=a.input,
               marginal=dict(H=int(H.sum()), C=int(C.sum()), R=int(R.sum()), S=int(S.sum()), S_on_positive_specimen_rows=int(Spos.sum())),
               sequential=dict(H=int(H.sum()), C=int((C & ~H).sum()), R=int((R & ~H & ~C).sum()), S=int((S & ~H & ~C & ~R).sum())),
               H_cells=int(np.unique(c[H]).size), H_dist_range_km=[float(dseed[c[H]].min()), float(dseed[c[H]].max())] if H.any() else None,
               seed_cells=int(seed.size), C_by_year=cbc_hits, R_cells=int(np.unique(c[R]).size),
               S_by_decade_years={f'{lo}-{hi}': int((S & (yrs[t] >= lo) & (yrs[t] <= hi)).sum()) for lo, hi in [(1902, 1909), (1910, 1919), (1920, 1929), (1930, 1940)]},
               removed=int(drop.sum()), kept=int((~drop).sum()),
               kept_by_era={'1902-39': int((~drop & (yrs[t] < 1940)).sum()), '1940-50': int((~drop & (yrs[t] >= 1940) & (yrs[t] <= 1950)).sum()),
                            '1951-65': int((~drop & (yrs[t] > 1950)).sum())},
               rules=dict(halo_km=a.halo_km, cbc_km=a.cbc_km, release_km=a.release_km))
    k = ~drop
    np.savez_compressed(a.out, t=t[k].astype(np.int32), row=np.asarray(b['row'])[k].astype(np.int32), col=np.asarray(b['col'])[k].astype(np.int32), w=w[k])
    np.savez_compressed(a.out.replace('.npz', '_dropped_rules.npz'), t=t, row=np.asarray(b['row']), col=np.asarray(b['col']), H=H, C=C, R=R, S=S)
    json.dump(rep, open(a.out.replace('.npz', '.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
