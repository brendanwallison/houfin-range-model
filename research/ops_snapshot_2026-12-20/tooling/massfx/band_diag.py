"""band_diag.py (ledger 706 pre-reg): does the fit exploit the deterministic Allee term to make weak viable cells that fail closed?
CAND2_F MAP replay, CPU, no refit. Bands on era-mean potential growth: strict [1, 1/mated(K_min)) and wide [1, 1.10).
Fails-closed set = 'mate-limited true sink' class of sink_table_v3 (closed replay from era-final state, ledger 705).
(1) pile-up histograms, (2) K at the floor, (3) BBS positive records (+ CBC / specimens if files are given), (4) decade series."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
from scipy.optimize import brentq
from src.model import age_fields as AFD

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
t00 = time.time(); log = lambda *s: print(f'[bd {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
yrs = np.asarray(M.years).astype(int); lam = np.asarray(R['lam']); NA = np.asarray(R['Na'])
gam = float(np.asarray(x['allee_gamma'])); mf = lambda N: np.asarray(af.allee_mated_fraction(jnp.asarray(gam * np.asarray(N, float))))
n50 = brentq(lambda N: float(mf(N)) - .5, 1e-9, 1.); KMIN = float(AFD._FLOOR); EDGE = 1. / float(mf(KMIN))
import occ_rule; _MF = np.asarray(af.allee_mated_fraction(gam * NA)); OCC = lambda tt: occ_rule.occupied(_MF, tt) # 12-09 user occupancy rule (occ_rule.py; CONSIDERATIONS 'Source-sink reach' 11-17)
Kf = np.asarray(x['K_flat']); log('K_flat', Kf.shape, 'min', float(Kf.min()), 'Kmin', KMIN, 'edge', EDGE, 'lam', lam.shape, 'NA', NA.shape)
if Kf.ndim == 2 and Kf.shape[1] != lam.shape[1]:
    Kf = Kf.T
Keff = Kf if float(Kf.min()) >= KMIN * .999 else Kf + KMIN   # K as used (floor added in age_fields)
meta = np.load(f'{C}/meta.npz', allow_pickle=True); l1 = np.asarray(meta['l1'])
lon = np.asarray(meta['lon']) if 'lon' in meta.files else None; log('meta keys', meta.files)
REG = {'Great Plains': l1 == 9, 'Eastern Temperate Forests': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
cls = np.load(f'{OUT}/sink_table_classes_v3.npz')
ERAS = [(1902, 1950), (1966, 1993), (1994, 2009), (2010, 2025)]
out = dict(n50=n50, Kmin=KMIN, edge=EDGE, eras={}, decades=[])
d = M.data; orow, ocol = np.asarray(d['obs_rows']), np.asarray(d['obs_cols']); oyr = yrs[np.asarray(d['obs_time_indices'])]; opos = np.asarray(d['observed_results']) > 0
lr, lc = np.asarray(M.rows), np.asarray(M.cols); cell_of = -np.ones((int(lr.max()) + 1, int(lc.max()) + 1), int); cell_of[lr, lc] = np.arange(len(lr))
ocell = cell_of[orow, ocol]
extra = {}
for nm in ('SPEC', 'CBC'):
    f = os.environ.get(f'BD_{nm}')
    if f and os.path.exists(f):
        z = np.load(f, allow_pickle=True); extra[nm] = {k: np.asarray(z[k]) for k in z.files}; log(nm, {k: v.shape for k, v in extra[nm].items()})

for y0, y1 in ERAS:
    e = f'{y0}_{y1}'; tt = (yrs >= y0) & (yrs <= y1); lp = lam[tt].mean(0); den = NA[tt].mean(0); occ = OCC(tt); K = Keff[tt].mean(0)
    strict = (lp >= 1) & (lp < EDGE); wide = (lp >= 1) & (lp < 1.10); fails = cls[f'{e}|mate-limited true sink']
    viable_out = (lp >= 1.10)
    E = dict()
    # (1) histograms
    bins = np.round(np.arange(.80, 1.3001, .005), 4)
    E['hist_bins'] = bins.tolist()
    E['hist'] = {r: dict(land=np.histogram(lp[rm], bins)[0].tolist(), occupied=np.histogram(lp[rm & occ], bins)[0].tolist()) for r, rm in REG.items()}

    def excess(sel, w):
        """mean count per .01 of lp in [1, 1+w) vs [1-w, 1) and [1+w, 1+2w); for strict w = .0084 rounded to .01."""
        n = lambda a, b: ((lp >= a) & (lp < b) & sel).sum() / ((b - a) / .01)
        return dict(below=float(n(1 - w, 1)), band=float(n(1, 1 + w)), above=float(n(1 + w, 1 + 2 * w)))
    E['excess'] = {r: {f'{s}_{w}': excess(rm & (occ if s == 'occ' else True), w) for s in ('land', 'occ') for w in (.01, .02, .05, .10)} for r, rm in REG.items()}
    # (2) floor binding
    nearK = K <= 1.1 * KMIN

    def share(sel):
        return dict(n=int(sel.sum()), K_near_floor=float(nearK[sel].mean()) if sel.any() else None, K_med_over_Kmin=float(np.median(K[sel]) / KMIN) if sel.any() else None,
                    den_med_over_n50=float(np.median(den[sel]) / n50) if sel.any() else None)
    E['floor'] = {nm: share(sel & occ) for nm, sel in (('strict band', strict), ('wide band', wide), ('fails closed', fails), ('viable >= 1.10', viable_out),
                                                         ('habitat sink', lp < 1))}
    E['floor_all_land'] = {nm: share(sel) for nm, sel in (('strict band', strict), ('wide band', wide), ('viable >= 1.10', viable_out), ('habitat sink', lp < 1))}
    # (3) records: BBS positives in the era
    m = (oyr >= y0) & (oyr <= y1) & opos & (ocell >= 0); pc = np.bincount(ocell[m], minlength=len(lp)); hasrec = pc > 0

    def rec(sel):
        return dict(cells=int(sel.sum()), cells_with_bbs_pos=int((hasrec & sel).sum()), bbs_pos_records=int(pc[sel].sum()),
                    pos_records_per_100_cells=float(100 * pc[sel].sum() / max(sel.sum(), 1)), share_of_all_pos=float(pc[sel].sum() / max(pc.sum(), 1)))
    E['bbs'] = {r: {nm: rec(sel & rm) for nm, sel in (('strict band', strict), ('wide band', wide), ('fails closed', fails), ('viable >= 1.10', viable_out),
                                                     ('habitat sink occupied', (lp < 1) & occ), ('viable 1.10-1.30', (lp >= 1.10) & (lp < 1.30)))} for r, rm in REG.items()}
    out['eras'][e] = E
    log(e, 'floor', {k: (v['n'], v['K_near_floor']) for k, v in E['floor'].items()})
    log(e, 'excess All occ', E['excess']['All']['occ_0.01'], E['excess']['All']['occ_0.1'], 'GP occ', E['excess']['Great Plains']['occ_0.1'])
    log(e, 'bbs All', {k: (v['cells'], v['cells_with_bbs_pos'], round(v['pos_records_per_100_cells'], 1)) for k, v in E['bbs']['All'].items()})
    np.savez_compressed(f'{OUT}/band_diag_{e}.npz', lp=lp, den=den, occ=occ, K=K, strict=strict, wide=wide, fails=fails, bbs_pos=pc)

# (4) decades
for d0 in range(1900, 2030, 10):
    tt = (yrs >= max(d0, yrs.min())) & (yrs <= d0 + 9)
    if not tt.any():
        continue
    lp = lam[tt].mean(0); den = NA[tt].mean(0); occ = OCC(tt); K = Keff[tt].mean(0)
    row = dict(decade=d0)
    for r in ('Great Plains', 'West'):
        rm = REG[r]; s = (lp >= 1) & (lp < EDGE) & rm; w = (lp >= 1) & (lp < 1.10) & rm
        row[r] = dict(land=int(rm.sum()), viable=int(((lp >= 1) & rm).sum()), occupied=int((occ & rm).sum()), occ_true_sink=int((occ & rm & (lp < 1)).sum()),
                      strict_land=int(s.sum()), strict_occ=int((s & occ).sum()), wide_land=int(w.sum()), wide_occ=int((w & occ).sum()),
                      wide_occ_K_near_floor=float((K[w & occ] <= 1.1 * KMIN).mean()) if (w & occ).any() else None,
                      wide_occ_breeder_share=float(den[w & occ].sum() / max(den[occ & rm].sum(), 1e-300)))
        if lon is not None and r == 'Great Plains':
            wp = rm & (lon < -99)
            row['GP_west_of_99W'] = dict(land=int(wp.sum()), occupied=int((occ & wp).sum()), wide_occ=int((w & occ & wp).sum()), occ_true_sink=int((occ & wp & (lp < 1)).sum()))
    out['decades'].append(row); log(d0, row['Great Plains'], row.get('GP_west_of_99W'), 'West', row['West'])
json.dump(out, open(f'{OUT}/band_diag.json', 'w'), indent=1)
log('BDDONE')
