"""One consistent table of House Finch juvenile (natal) dispersal distances: BBL band data vs the model's juvenile kernels
vs Veit & Lewis (1996) as published. Every row reports the same quantities:
  n | share at the banding site (unit stated) | mean / median among movers | movers > 155 / > 483 km | all birds > 155 / > 483
BBL rows also report the share in the same 54 km grid cell and the mean among cell leavers (the like-for-like unit for k0).

BBL filter (natal_lik.read_pairs, the model's movement likelihood and the Methods' n = 143 East line): banded age L / HY
(age_code 4 / 2) in Apr-Sep; first encounter (event_type E) in Apr-Jul of a LATER calendar year; band-only finds
(how_obtained 98) excluded. Regions as SURVIVAL_BBL_SCOPING s.1.1 / 2.2 (banding longitude): West < 100W, Plains 100-95W,
central-East 95-80W, East >= 80W. At-site = same 10-minute block (floor(6 lat), floor(6 lon) equal at both ends; 94% of
bandings are block centroids). Movers = off the banding block. Distances: haversine, R 6371 km.
Model rows: the stored juvenile FFT stacks of the _vlF inputs (V&L-faithful area density exp(-(r/b)^a)/r, a .468,
b 13.715 / 24.937 / 41.056 km for J110 / J200 / J330), summed over the 12 wedge x band kernels; r = cell-centre distance
(toroidal grid, 54 km). Own-cell mass k0 replaces at-site; movers = off own cell. Band shares: hard cell-centre cut at
155.36 / 482.74 km, plus the model's smooth logistic band split (the shares the kernel stack actually carries).
Usage (WSL venv, CPU): python natal_table.py OUT_CSV
"""
import sys, pickle
import numpy as np
import pandas as pd
from scipy.special import gamma as G, gammaincc

CSV = '/mnt/e/Datasets/houfin/bbl/raw_2025/NABBP_2025_grp_37.csv'
REF = '/mnt/e/Datasets/houfin/grid54/ref_grid_54km.tif'
SHP = '/mnt/e/Datasets/houfin/grid54/inputs_shape'
S1, S2 = 155.36162529769288, 482.7446923028151
A = 0.468
KERNELS = [('J110', 'J110_established1951_vlF', 13.715), ('J200', 'J200_established1951_vlF', 24.937),
           ('J330', 'established1951_vlF', 41.056)]


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load():
    cols = ['band', 'event_type', 'event_month', 'event_year', 'iso_subdivision', 'lat_dd', 'lon_dd', 'age_code',
            'how_obtained_code']
    df = pd.read_csv(CSV, usecols=cols, dtype=str)
    for c in ('event_month', 'event_year', 'lat_dd', 'lon_dd'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna(subset=['event_month', 'event_year', 'lat_dd', 'lon_dd'])


def pairs(df, band_months=(4, 9), enc_months=(4, 7), min_gap=1, excl98=True, first=True, banding_year=False):
    B = df[(df.event_type == 'B') & df.age_code.isin(['2', '4']) & df.event_month.between(*band_months)]
    E = df[(df.event_type == 'E') & df.event_month.between(*enc_months)]
    if excl98:
        E = E[E.how_obtained_code.fillna('') != '98']
    m = B.merge(E, on='band', suffixes=('_b', '_e'))
    if banding_year:     # SURVIVAL_BBL_SCOPING's 'years since banding': banding year runs Apr-Mar
        by = lambda y, mo: np.where(mo >= 4, y, y - 1)
        m = m[by(m.event_year_e, m.event_month_e) - by(m.event_year_b, m.event_month_b) >= min_gap]
    else:
        m = m[m.event_year_e - m.event_year_b >= min_gap]
    if first:
        m = m.sort_values(['event_year_e', 'event_month_e']).drop_duplicates('band', keep='first')
    m = m.assign(d=hav(m.lat_dd_b, m.lon_dd_b, m.lat_dd_e, m.lon_dd_e))
    blk = lambda la, lo: np.floor(la * 6).astype(int) * 100000 + np.floor(lo * 6).astype(int)
    m = m.assign(same_block=blk(m.lat_dd_b, m.lon_dd_b) == blk(m.lat_dd_e, m.lon_dd_e))
    import rasterio
    from rasterio.warp import transform as crs_transform
    with rasterio.open(REF) as src:
        cell = []
        for la, lo in ((m.lat_dd_b, m.lon_dd_b), (m.lat_dd_e, m.lon_dd_e)):
            xs, ys = crs_transform('EPSG:4326', src.crs, list(lo), list(la))
            r, c = rasterio.transform.rowcol(src.transform, xs, ys)
            cell.append(np.asarray(r) * 100000 + np.asarray(c))
    return m.assign(same_cell=cell[0] == cell[1])


def bbl_row(name, filt, m):
    d, mv = m.d.values, ~m.same_block.values
    dm, lv = d[mv], d[~m.same_cell.values]
    return dict(row=name, source='BBL', filter=filt, n=len(d), site_unit='10-min block (~18 x 14 km)',
                share_at_site=(~mv).mean(), mover_mean_km=dm.mean(), mover_median_km=np.median(dm),
                movers_gt155=(dm > S1).mean(), movers_gt483=(dm > S2).mean(),
                all_gt155=(d > S1).mean(), all_gt483=(d > S2).mean(),
                share_same_54km_cell=m.same_cell.mean(), cell_leaver_mean_km=lv.mean() if len(lv) else np.nan,
                cell_leaver_median_km=np.median(lv) if len(lv) else np.nan,
                leavers_gt155=(lv > S1).mean() if len(lv) else np.nan, leavers_gt483=(lv > S2).mean() if len(lv) else np.nan,
                share_d_lt1km=(d < 1).mean(), max_km=d.max(),
                n_movers=int(mv.sum()), all_median_km=np.median(d), all_q90_km=np.percentile(d, 90))


def wb_sf(x, b, a=A):            # 1-D Weibull-type distance density f ~ exp(-(d/b)^a): P(D > x)
    return gammaincc(1 / a, (x / b) ** a)


def wb_mean_tail(x, b, a=A):     # share of the MEAN contributed by distances > x
    return gammaincc(2 / a, (x / b) ** a)


def wb_median(b, a=A):
    from scipy.special import gammainccinv
    return b * gammainccinv(1 / a, .5) ** (1 / a)


def kernel_rows():
    rows = []
    for name, d, b in KERNELS:
        md = pickle.load(open(f'{SHP}/{d}/metadata.pkl', 'rb'))
        st = np.real(np.fft.ifft2(np.asarray(md['juvenile_fft_kernel_stack']))).astype(np.float64)
        K, Ly, Lx = st.shape
        master = st.sum(0); master /= master.sum()
        x = np.where(np.arange(Lx) <= Lx // 2, np.arange(Lx), np.arange(Lx) - Lx)
        y = np.where(np.arange(Ly) <= Ly // 2, np.arange(Ly), np.arange(Ly) - Ly)
        r = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2) * 54.0
        k0 = master[0, 0]; mv = r > 0
        w = master[mv] / (1 - k0)
        order = np.argsort(r[mv]); cdf = np.cumsum(w[order]); med = r[mv][order][np.searchsorted(cdf, .5)]
        labels = [str(s) for s in md.get('juvenile_kernel_labels', [])]
        band_mass = [st[i::3].sum() / st.sum() for i in range(3)] if K == 12 else [np.nan] * 3
        rows.append(dict(row=f'model {name} (V&L-faithful, b {b} km)', source='model kernel',
                         filter=f'_vlF juvenile stack ({d}); a .468; continuous mover mean {b * G(2 / A) / G(1 / A):.1f} km',
                         n=np.nan, site_unit='own 54 km cell (k0)', share_at_site=k0,
                         mover_mean_km=(w * r[mv]).sum(), mover_median_km=med,
                         movers_gt155=w[r[mv] > S1].sum(), movers_gt483=w[r[mv] > S2].sum(),
                         all_gt155=master[r > S1].sum(), all_gt483=master[r > S2].sum(),
                         share_same_54km_cell=k0, cell_leaver_mean_km=(w * r[mv]).sum(),
                         cell_leaver_median_km=med, leavers_gt155=w[r[mv] > S1].sum(), leavers_gt483=w[r[mv] > S2].sum(),
                         all_mean_km=(master * r).sum(), smooth_band_shares='/'.join(f'{v:.3f}' for v in band_mass),
                         continuous_mean_km=b * G(2 / A) / G(1 / A), continuous_median_km=wb_median(b),
                         continuous_gt155=wb_sf(S1, b), continuous_gt483=wb_sf(S2, b), labels=';'.join(labels[:3])))
    return rows


def vl_row():
    b = 41.056; stay = 12 / 45; mu = b * G(2 / A) / G(1 / A)
    return dict(row='Veit & Lewis 1996 as published', source='literature',
                filter='45 MA hatching-year birds retrapped (no season restriction); 12 did not move; Weibull fitted to 33 movers',
                n=45, site_unit='V&L "did not move" (their trap site)', share_at_site=stay, mover_mean_km=mu,
                mover_median_km=wb_median(b), movers_gt155=wb_sf(S1, b), movers_gt483=wb_sf(S2, b),
                all_gt155=(1 - stay) * wb_sf(S1, b), all_gt483=(1 - stay) * wb_sf(S2, b), n_movers=33,
                movers_gt700=wb_sf(700, b), mean_share_from_gt483=wb_mean_tail(S2, b), mean_share_from_gt700=wb_mean_tail(700, b),
                mean_from_le700_km=mu * (1 - wb_mean_tail(700, b)))


def main(out):
    df = load()
    rows = []
    nat = pairs(df)
    lon = nat.lon_dd_b
    filt = 'banded L/HY Apr-Sep; first encounter Apr-Jul of a later year; band-only (98) excluded'
    rows.append(bbl_row('BBL natal, all regions', filt, nat))
    for nm, sel in [('East (>= 80W)', lon >= -80), ('central-East (95-80W)', (lon < -80) & (lon >= -95)),
                    ('Plains (100-95W)', (lon < -95) & (lon >= -100)), ('West (< 100W)', lon < -100)]:
        rows.append(bbl_row(f'BBL natal, {nm}', filt, nat[sel.values]))
    ma = lambda m: m[(m.iso_subdivision_b == 'US-MA') & (m.event_year_b <= 1990)]
    rows.append(bbl_row('BBL Massachusetts banded young <= 1990, natal', filt + '; banded in US-MA, <= 1990', ma(nat)))
    anys = pairs(df, band_months=(1, 12), enc_months=(1, 12))
    rows.append(bbl_row('BBL Massachusetts banded young <= 1990, any season >= 1 yr',
                        'banded L/HY any month; first encounter any month of a later year; 98 excluded; US-MA, <= 1990', ma(anys)))
    anyb = pairs(df, band_months=(1, 12), enc_months=(1, 12), banding_year=True)
    rows.append(bbl_row('BBL Massachusetts banded young <= 1990, any season >= 1 banding yr (scoping)',
                        'banded L/HY any month; first encounter any month >= 1 banding year (Apr-Mar) later; 98 excluded; US-MA, <= 1990', ma(anyb)))
    any0 = pairs(df, band_months=(1, 12), enc_months=(1, 12), min_gap=0)
    any0 = any0[(any0.event_year_e > any0.event_year_b) | (any0.event_month_e > any0.event_month_b)]
    rows.append(bbl_row('BBL Massachusetts banded young <= 1990, any season incl. same year',
                        'banded L/HY any month; first encounter in a later month (same year allowed); 98 excluded; US-MA, <= 1990', ma(any0)))
    rows += kernel_rows()
    rows.append(vl_row())
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False, float_format='%.4g')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(t.drop(columns=['filter', 'labels'], errors='ignore').to_string())
    # 142 / 144 reconciliation (scoping filter = all later-year Apr-Jul encounters, no dedup, 98 kept)
    sc = pairs(df, excl98=False, first=False)
    for lab, m in (('Methods/natal_lik filter', nat), ('scoping filter (n 316)', sc)):
        e = m[m.lon_dd_b >= -80].d.values
        print(lab, 'all n', len(m), '| East n', len(e), 'median %.1f q90(linear) %.1f q90(lower/higher) %.1f / %.1f'
              % (np.median(e), np.percentile(e, 90), np.percentile(e, 90, method='lower'), np.percentile(e, 90, method='higher')))
    x = sc[sc.duplicated('band', keep=False) | (sc.how_obtained_code_e == '98')]
    print(x[['band', 'event_year_b', 'event_year_e', 'event_month_e', 'how_obtained_code_e', 'lon_dd_b', 'd']].to_string())


if __name__ == '__main__':
    main(sys.argv[1])
