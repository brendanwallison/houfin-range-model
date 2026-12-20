"""Process-level validation diagnostics (added 2026-11-06; called from map_diagnostics.main).

Why: the count likelihood cannot see the low-density dynamics that decide establishment -- a zero costs about mu, and
establishment (half of breeders mated) happens at densities ~25x below route detectability. These figures check the
dynamics against evidence that does not depend on the count -> bird conversion (research record: SANDBOX_INVASION_SHAPE
ZERO-COST, ESTABLISHMENT-LAG LIT, PRESENCE, FIG04-SPLIT, RUNGE).

  19_establishment_timing.png   model 'mating common' year (mated fraction >= .25 / .5 in a state's BBS-route cells; first
                                and 5-yr sustained) vs the documented window [first occurrence, first breeding]
                                (config/validation/establishment_windows.json) + the data's first BBS detection; map of
                                each cell's sustained establishment year.
  20_premature_establishment.png cells mating-common before their state's documented first occurrence, and before the
                                cell's own first BBS detection (cells first detected after 1970); years early.
  21_invisible_band.png         share of occupied cell-years below the mating threshold / between mating and route
                                detectability ('invisible' to the likelihood) / above detectability, by region over time.
  22_cbc_presence.png           early-CBC presences (1902-65; absences ignored) under the model: P(detect) per presence,
                                by region and era (needs population_model.cbc_likelihood.file).
  23_runge_contribution.png     Runge et al. 2006 breeding contribution C by era (needs <run_dir>/contribution_audit/
                                annual_budget.npz from research/exp/run_contribution_audit.py).
  23c_runge_binary.png          23 in three realised classes: clear source (C > 1.05) / at replacement / clear sink (C < .95).
  23d_runge_vs_lambda.png       habitat (fig 07 fold rule per Runge era, 23_lambda_era_fields.npz from the sim) vs realised
                                C class; C vs no-dispersal local breeder replacement (budget), three classes each.
  23e_runge_era_change.png      moves among the three C classes and Delta C between the Runge eras, by CEC Level I region.
  04b_corrected_fitted_mean.png fig 04's fitted mean is the MEDIAN-route expectation; here the model's MEAN count (Jensen
                                correction for fitted route effects + unseen routes at the mean route), all and by region,
                                plus the data's within-observer x route paired trends.
Every figure is optional: a missing input returns {"skipped": reason}.
"""
import csv, json, os
from pathlib import Path
import numpy as np

# Regions are CEC Level I ecoregions (user rule 2026-11-07: never lat/lon boxes; the old west/plains/east longitude bands put
# the prairie-Midwest edge in "plains"). Raster on the model lattice: <ref_raster dir>/regions/cec_level1_54km.tif, or
# data_config regions.cec_level1. Ordered roughly west -> east; Level I codes absent from the sample are dropped.
CEC_L1 = {7: "Marine West Coast Forest", 11: "Mediterranean California", 6: "NW Forested Mountains", 10: "N. Am. Deserts",
          13: "Temperate Sierras", 12: "S. Semiarid Highlands", 9: "Great Plains", 3: "Taiga", 5: "Northern Forests",
          8: "Eastern Temperate Forests", 14: "Tropical Dry Forests", 15: "Tropical Humid Forests", 2: "Tundra", 4: "Hudson Plain"}


def _expand(p):
    return os.path.expandvars(str(p))


def _eco(dcfg, rows, cols):
    """CEC Level I code of each (row, col) on the model grid (0 = none). Raises if the raster is missing: a regional panel
    must never silently fall back to longitude bands."""
    import rasterio
    p = (dcfg.get("regions") or {}).get("cec_level1") or str(Path(_expand(dcfg["grid"]["ref_raster"])).parent / "regions" / "cec_level1_54km.tif")
    p = _expand(p)
    if not Path(p).exists():
        raise FileNotFoundError(f"CEC Level I raster not found at {p} (build: research scratch build_eco_l1.py)")
    with rasterio.open(p) as s, rasterio.open(_expand(dcfg["grid"]["ref_raster"])) as r:
        if (s.height, s.width) != (r.height, r.width) or not np.allclose(tuple(s.transform)[:6], tuple(r.transform)[:6]):
            raise ValueError(f"{p} is not on the model lattice of {dcfg['grid']['ref_raster']}")
        L1 = s.read(1)
    return np.asarray(L1)[np.asarray(rows), np.asarray(cols)].astype(int)


def _eco_regions(codes, weight=None, min_n=1):
    """[(name, mask)] for each CEC Level I region with at least min_n members (or weight) in `codes`."""
    w = np.ones(codes.shape) if weight is None else weight
    return [(nm, codes == c) for c, nm in CEC_L1.items() if w[codes == c].sum() >= min_n]


def _panel_grid(n, ncol=5, w=4.2, h=3.6):
    import matplotlib.pyplot as plt
    nr = int(np.ceil(n / ncol)); nc = min(n, ncol)
    fig, ax = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False)
    for a_ in ax.ravel()[n:]:
        a_.axis("off")
    return fig, ax.ravel()[:n]


def _lonlat(ref_raster, rows, cols):
    import rasterio
    from rasterio.warp import transform
    with rasterio.open(_expand(ref_raster)) as s:
        xx, yy = rasterio.transform.xy(s.transform, rows, cols)
        lon, lat = transform(s.crs, "EPSG:4326", xx, yy)
        return np.asarray(lon), np.asarray(lat), s


def _cell_of(src, land, lat, lon):
    from rasterio.warp import transform
    xs, ys = transform("EPSG:4326", src.crs, [lon], [lat]); r, c = src.index(xs[0], ys[0])
    if 0 <= r < land.shape[0] and 0 <= c < land.shape[1] and land[r, c]:
        return r, c
    lr, lc = np.nonzero(land); i = int(np.argmin((lr - r) ** 2 + (lc - c) ** 2))
    return int(lr[i]), int(lc[i])


def _thresholds(sim):
    """Mating-.5 density and route-detection-.5 mean on the route-count scale (both in the model's own units)."""
    from src.model.age_forward import allee_mated_fraction
    lat = sim["latents"]
    gamma = float(np.ravel(np.asarray(sim["allee_gamma"]))[0])
    xs = np.logspace(-4, 2, 4000)
    mated = np.asarray(allee_mated_fraction(xs))
    n_mate50_rel = float(xs[np.argmax(mated >= .5)] / gamma)
    conc = float(np.ravel(np.asarray(lat.get("concentration", 1.)))[0]); kap = float(np.ravel(np.asarray(lat.get("obs_conc_kappa", 0.)))[0])
    mus = np.logspace(-4, 3, 4000); ph = conc * ((mus ** 4 + 1e-12) ** .25) ** kap   # smooth floor, as the model (A5-1)
    pdet = 1. - (1. + mus / ph) ** (-ph)
    return gamma, n_mate50_rel, float(mus[np.argmax(pdet >= .5)]), conc, kap


def _mated(sim, N_rel):
    from src.model.age_forward import allee_mated_fraction
    gamma = float(np.ravel(np.asarray(sim["allee_gamma"]))[0])
    return np.asarray(allee_mated_fraction(gamma * N_rel))


def establishment_figures(sim, data, dcfg, years, rows, cols, shape, out_dir, windows_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    spec = json.load(open(windows_path)); bbs = Path(_expand(spec["bbs_dir"]))
    if not (bbs / "Routes.csv").exists():
        return {"skipped": f"no BBS release at {bbs}"}
    # 2026-11-10 (audit A3-4): mate finding acts on the BREEDERS of year t (Na_grid[t] = winter survivors, all breed), the
    # forward model's census -- was the post-breeding total Na + Nj
    N = np.asarray(sim["Na_grid"])                                                     # (T, Ny, Nx), relative
    land = np.asarray(data["land_mask"]).astype(bool); yrs = np.asarray(years).astype(int)
    M = _mated(sim, N)                                                                 # mated fraction per cell-year
    def sustained_year(series, th, k=5):
        above = series >= th; ok = [i for i in range(len(yrs) - k + 1) if above[i:i + k].all()]
        return int(yrs[ok[0]]) if ok else None
    routes = {}
    with open(bbs / "Routes.csv", newline="", encoding="latin-1") as fh:
        for r in csv.DictReader(fh):
            try:
                routes[(int(r["CountryNum"]), int(r["StateNum"]), int(r["Route"]))] = (float(r["Latitude"]), float(r["Longitude"]))
            except ValueError:
                pass
    _, _, src = _lonlat(dcfg["grid"]["ref_raster"], rows[:1], cols[:1])
    import rasterio
    rows_out, metrics = [], {}
    with rasterio.open(_expand(dcfg["grid"]["ref_raster"])) as s:
        for st, w in spec["states"].items():
            f = bbs / "States" / f"{st}.csv"
            if not f.exists():
                continue
            keys, first = set(), None
            with open(f, newline="", encoding="latin-1") as fh:
                for r in csv.DictReader(fh):
                    k = (int(r["CountryNum"]), int(r["StateNum"]), int(r["Route"])); keys.add(k)
                    if r["AOU"].strip() == "05190" and r["RPID"].strip() == "101" and int(r["SpeciesTotal"]) > 0:
                        first = min(first or 9999, int(r["Year"]))
            cells = sorted({_cell_of(s, land, *routes[k]) for k in keys if k in routes})
            if not cells:
                continue
            cr = np.array([c[0] for c in cells]); cc = np.array([c[1] for c in cells])
            series = M[:, cr, cc].max(1)
            first_cross = {th: (int(yrs[np.argmax(series >= th)]) if (series >= th).any() else None) for th in (.25, .5)}
            sus = {th: sustained_year(series, th) for th in (.25, .5)}
            crossings = int(np.sum((series[1:] >= .5) & (series[:-1] < .5)))
            rows_out.append((st, w["occ"], w["breed"], first, first_cross, sus, crossings))
    if not rows_out:
        return {"skipped": "no documented states found in the BBS release"}
    off = np.array([r[5][.5] - r[2] for r in rows_out if r[5][.5]])
    inside = np.array([((r[1] or -9999) <= (r[5][.5] or 0) <= r[2]) for r in rows_out])
    metrics = dict(n_states=len(rows_out), sustained50_minus_first_breeding_median=float(np.median(off)) if off.size else None,
                   sustained50_minus_first_breeding_mean_abs=float(np.mean(np.abs(off))) if off.size else None,
                   share_within_window=float(inside.mean()), upward_crossings_gt1=int(sum(r[6] > 1 for r in rows_out)),
                   states={r[0]: dict(occ=r[1], breed=r[2], first_bbs=r[3], first25=r[4][.25], first50=r[4][.5],
                                      sustained25=r[5][.25], sustained50=r[5][.5], crossings50=r[6]) for r in rows_out})
    # cell map of sustained establishment year (theta .5)
    est = np.full(shape, np.nan)
    for r_, c_ in zip(rows, cols):
        y = sustained_year(M[:, r_, c_], .5)
        if y is not None:
            est[r_, c_] = y
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.5), gridspec_kw=dict(width_ratios=[1, 1.3]))
    order = sorted(range(len(rows_out)), key=lambda i: rows_out[i][2])
    for j, i in enumerate(order):
        st, occ, brd, fb, fc, sus, cr_ = rows_out[i]
        ax[0].plot([occ or brd - 15, brd], [j, j], color="0.75", lw=6, solid_capstyle="butt")
        if fc[.25]: ax[0].plot(fc[.25], j, "o", mfc="none", mec="#2166ac")
        if sus[.5]: ax[0].plot(sus[.5], j, "o", color="#2166ac")
        if fb: ax[0].plot(fb, j, "x", color="#b2182b")
        if cr_ > 1: ax[0].text(1902, j, "!", color="red")
    ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([rows_out[i][0] for i in order], fontsize=8)
    ax[0].set(xlim=(1930, 2000), xlabel="year",
              title=f"Establishment vs documented window (grey: first occurrence -> first breeding)\n"
                    f"filled: model sustained mated>=.5; open: first mated>=.25; x: data first BBS detection\n"
                    f"median offset vs first breeding {metrics['sustained50_minus_first_breeding_median']:+.0f} yr; "
                    f"within window {metrics['share_within_window']:.0%}")
    im = ax[1].imshow(est, cmap="viridis", vmin=1900, vmax=2025); ax[1].axis("off")
    ax[1].set_title("Cell establishment year (mated fraction >= .5 for 5 yr)"); fig.colorbar(im, ax=ax[1], fraction=.035)
    fig.tight_layout(); fig.savefig(out_dir / "19_establishment_timing.png", dpi=130); plt.close(fig)
    # premature establishment map
    obs_r, obs_c = np.asarray(data["obs_rows"]), np.asarray(data["obs_cols"])
    ridx = np.asarray(data["obs_obsroute_idx"]) if "obs_obsroute_idx" in data else np.zeros(obs_r.size, int)
    yobs = np.asarray(data["observed_results"]); tobs = yrs[np.asarray(data["obs_time_indices"])]
    pos = (ridx >= 0) & (yobs > 0)
    firstdet = np.full(shape, np.nan)
    for r_, c_, y in zip(obs_r[pos], obs_c[pos], tobs[pos]):
        if np.isnan(firstdet[r_, c_]) or y < firstdet[r_, c_]:
            firstdet[r_, c_] = y
    early = np.where(np.isfinite(est) & np.isfinite(firstdet) & (firstdet > 1970), firstdet - est, np.nan)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6.5))
    im = ax.imshow(np.where(early > 0, early, np.nan), cmap="Reds", vmin=0, vmax=40); ax.axis("off")
    ax.imshow(np.where(land & ~np.isfinite(early), 0., np.nan), cmap="Greys", vmin=0, vmax=4)
    ax.set_title("Premature establishment: years the model is mating-common BEFORE the cell's first BBS detection\n"
                 "(cells first detected after 1970)"); fig.colorbar(im, ax=ax, fraction=.035, label="years early")
    fig.tight_layout(); fig.savefig(out_dir / "20_premature_establishment.png", dpi=130); plt.close(fig)
    e = early[np.isfinite(early)]
    metrics["premature_cells"] = dict(n=int(e.size), share_gt10yr=float((e > 10).mean()) if e.size else None,
                                      median_years_early=float(np.median(e)) if e.size else None)
    return metrics


def invisible_band(sim, data, dcfg, years, rows, cols, out_dir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    gamma, n_mate50, mu_det50, conc, kap = _thresholds(sim)
    scale = float(np.asarray(data["pop_scalar"]))
    # 2026-11-10 (audits A3-1 / A3-4): breeders Na_grid[t] are both the mate-finding census and the BBS-expected quantity
    # (expected count = pop_scalar x Na[t]); was the post-breeding total
    N = np.asarray(sim["Na_grid"])[:, rows, cols]
    eco = _eco(dcfg, rows, cols)
    occ = N * scale > 1e-4
    lo = N < n_mate50; hi = N * scale >= mu_det50; mid = ~lo & ~hi
    yrs = np.asarray(years).astype(int)
    regs = _eco_regions(eco, occ.any(0).astype(float), min_n=5)
    fig, ax = _panel_grid(len(regs)); out = {}
    for a_, (reg, m) in zip(ax, regs):
        m = m[None, :]
        tot = np.maximum((occ & m).sum(1), 1)
        shares = [((occ & b) & m).sum(1) / tot for b in (lo, mid, hi)]
        a_.stackplot(yrs, *shares, labels=["below mating threshold", "invisible band (mated, undetectable)", "detectable"],
                     colors=["#d9d9d9", "#fdae61", "#2c7bb6"])
        a_.set(title=f"{reg} (CEC L1)", xlabel="year", ylim=(0, 1)); out[reg] = dict(invisible_share_1960=float(shares[1][yrs == 1960][0]),
                                                                            invisible_share_2010=float(shares[1][yrs == 2010][0]))
    ax[0].set_ylabel("share of occupied cells"); ax[0].legend(loc="upper left", fontsize=7)
    fig.suptitle(f"Density bands (route-count scale): mating .5 at {n_mate50 * scale:.3f}, route detection .5 at {mu_det50:.2f} "
                 "-- the likelihood barely sees the orange band (a zero costs ~mu)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / "21_invisible_band.png", dpi=130); plt.close(fig)
    out.update(mating50_route_counts=n_mate50 * scale, detect50_route_counts=mu_det50)
    return out


def cbc_presence(sim, data, cfg, dcfg, years, rows, cols, shape, out_dir, k=0.43724203275856455):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f = ((cfg.get("population_model", {}) or {}).get("cbc_likelihood") or {}).get("file")
    if not f or not Path(_expand(f)).exists():
        return {"skipped": "no population_model.cbc_likelihood.file"}
    c = np.load(_expand(f)); scale = float(np.asarray(data["pop_scalar"]))
    N = (np.asarray(sim["Na_grid"]) + np.asarray(sim["Nj_grid"]))[:, rows, cols] * scale
    yrs = np.asarray(years).astype(int)
    pos = c["cbc_count"] > 0
    src, wl, ws = c["cbc_source_idx"], c["cbc_w_local"], c["cbc_w_seasonal"]
    eco_land = _eco(dcfg, rows, cols)
    j = np.flatnonzero(pos); t = c["cbc_t"][j]; ci = c["cbc_circle"][j]
    s = np.maximum(src[ci], 0); w = np.where(src[ci] >= 0, np.maximum(wl[ci], ws[ci]), 0.)
    A = np.sum(N[t[:, None], s] * w, axis=1)
    p = -np.expm1(-k * np.log1p(A / k))
    ceco = eco_land[s[np.arange(len(s)), np.argmax(wl[ci], 1)]]       # ecoregion of the circle's main local source cell
    out = {}
    for reg, mreg in _eco_regions(ceco):
        for lo_, hi_ in ((1902, 1939), (1940, 1959), (1960, 1965)):
            m = mreg & (yrs[t] >= lo_) & (yrs[t] <= hi_)
            if m.any():
                out[f"{reg}_{lo_}_{hi_}"] = dict(n=int(m.sum()), cost=float(-np.log(np.maximum(p[m], 1e-300)).sum()),
                                                share_p_lt_05=float((p[m] < .05).mean()), share_p_lt_001=float((p[m] < .001).mean()))
    grid = np.full(shape, np.nan)
    cell_r, cell_c = rows[s[np.arange(len(s)), np.argmax(wl[ci], 1)]], cols[s[np.arange(len(s)), np.argmax(wl[ci], 1)]]
    for r_, c_, pv in zip(cell_r, cell_c, p):
        grid[r_, c_] = pv if np.isnan(grid[r_, c_]) else min(grid[r_, c_], pv)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1); ax.axis("off"); fig.colorbar(im, ax=ax, fraction=.035, label="min P(detect)")
    ax.set_title("Early-CBC presences (1902-65) under the model: lowest P(detect) per cell (red = presence the model calls impossible)")
    fig.tight_layout(); fig.savefig(out_dir / "22_cbc_presence.png", dpi=130); plt.close(fig)
    return out


def runge_figure(run_dir, dcfg, shape, out_dir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    f = Path(run_dir) / "contribution_audit" / "annual_budget.npz"
    if not f.exists():
        return {"skipped": f"no {f} (run research/exp/run_contribution_audit.py)"}
    z = np.load(f); yrs = z["years"]; lr, lc = z["land_rows"], z["land_cols"]
    eras = [(1966, 1993), (1994, 2009), (2010, 2025)]
    # Which cells to SHOW: mean breeders >= 1e-4 x the densest cell (was 1e-2, which hid the moderately occupied Great Plains
    # behind coastal California's densities -- user, 2026-11-08). The breeder-weighted summaries are insensitive to this
    # (the extra cells carry little weight); per-region (CEC GP / ETF) summaries are added so the Plains get their own number.
    try:
        eco = _eco(dcfg, lr, lc)
    except Exception:
        eco = None
    fig, ax = plt.subplots(1, 3, figsize=(18, 5)); out = {}
    for a_, (lo, hi) in zip(ax, eras):
        t = (yrs >= lo) & (yrs <= hi) & (z["pulse"].max(1) == 0)
        num, den = z["breeder_contribution"][t].sum(0), z["input_adult"][t].sum(0)
        C = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 1e-20)
        occ = den / max(t.sum(), 1) >= 1e-4 * np.nanmax(den / max(t.sum(), 1))
        g = np.full(shape, np.nan); g[lr, lc] = np.where(occ, C, np.nan)
        im = a_.imshow(g, cmap="RdBu", norm=TwoSlopeNorm(1., .3, 2.)); a_.axis("off")
        out[f"{lo}_{hi}"] = dict(breeder_weighted_C=float(np.nansum(C[occ] * den[occ]) / den[occ].sum()),
                                 source_breeder_share=float(den[occ & (C > 1)].sum() / den[occ].sum()), cells_shown=int(occ.sum()))
        reg_txt = ""
        if eco is not None:
            for code, nm in ((9, "GP"), (8, "ETF")):
                m = occ & (eco == code)
                if m.any() and den[m].sum() > 0:
                    out[f"{lo}_{hi}"][f"C_{nm}"] = float(np.nansum(C[m] * den[m]) / den[m].sum())
                    out[f"{lo}_{hi}"][f"cells_{nm}"] = int(m.sum())
                    reg_txt += f"; {nm} C {out[f'{lo}_{hi}'][f'C_{nm}']:.2f}"
        a_.set_title(f"Runge C {lo}-{hi}; source share {out[f'{lo}_{hi}']['source_breeder_share']:.2f}{reg_txt}", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=.02, label="C (>1 source)")
    fig.savefig(out_dir / "23_runge_contribution.png", dpi=130); plt.close(fig)
    return out


def _eco_level(dcfg, rows, cols, level):
    """CEC Level `level` (1 or 2) code per (row, col) + {code: label}; None if the raster is absent (level 2 is optional)."""
    import rasterio
    d = Path(_expand(dcfg["grid"]["ref_raster"])).parent / "regions"
    tif, js = d / f"cec_level{level}_54km.tif", d / f"cec_level{level}_54km.json"
    if not tif.exists():
        return None, None
    with rasterio.open(tif) as s:
        codes = np.asarray(s.read(1))[np.asarray(rows), np.asarray(cols)].astype(int)
    meta = json.loads(js.read_text())["classes"] if js.exists() else {}
    if level == 1:
        names = {int(k): str(v).title() for k, v in meta.items()}
    else:
        names = {int(k): f"{v['code']} {str(v['name']).title()}" for k, v in meta.items()}
    return codes, names


def runge_regions_figure(run_dir, dcfg, out_dir, min_share=.005, min_share_l2=.002):
    """Breeder-weighted Runge C by CEC Level I and Level II ecoregion x era (user, 2026-11-08), as annotated heatmaps.
    Rows sorted by breeder share; regions holding < min_share of an era's breeders are omitted (listed in the json)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    f = Path(run_dir) / "contribution_audit" / "annual_budget.npz"
    if not f.exists():
        return {"skipped": f"no {f}"}
    z = np.load(f); yrs = z["years"]; lr, lc = z["land_rows"], z["land_cols"]
    eras = [(1966, 1993), (1994, 2009), (2010, 2025)]
    per_era = []
    for lo, hi in eras:
        t = (yrs >= lo) & (yrs <= hi) & (z["pulse"].max(1) == 0)
        per_era.append((z["breeder_contribution"][t].sum(0), z["input_adult"][t].sum(0)))
    levels = [(lv,) + _eco_level(dcfg, lr, lc, lv) for lv in (1, 2)]
    levels = [(lv, c, n) for lv, c, n in levels if c is not None]
    out = {}
    fig, axes = plt.subplots(1, len(levels), figsize=(9.5 * len(levels), 12), gridspec_kw=dict(width_ratios=[1] * len(levels)))
    fig.subplots_adjust(wspace=.95, left=.2)
    axes = np.atleast_1d(axes)
    norm = TwoSlopeNorm(1., .7, 1.3)
    for ax_, (lv, codes, names) in zip(axes, levels):
        tot = sum(den.sum() for _, den in per_era)
        rows_ = []
        for code in np.unique(codes[codes > 0]):
            m = codes == code
            share = sum(den[m].sum() for _, den in per_era) / max(tot, 1e-20)
            Cs = [float(num[m].sum() / den[m].sum()) if den[m].sum() > 0 else np.nan for num, den in per_era]
            rows_.append((share, names.get(int(code), str(code)), Cs))
        rows_.sort(key=lambda r: -r[0])
        thr = min_share if lv == 1 else min_share_l2
        keep = [r for r in rows_ if r[0] >= thr]
        out[f"level{lv}"] = {r[1]: dict(breeder_share=r[0], **{f"C_{lo}_{hi}": c for (lo, hi), c in zip(eras, r[2])}) for r in rows_}
        M = np.array([r[2] for r in keep])
        im = ax_.imshow(M, cmap="RdBu", norm=norm, aspect="auto")
        for i, r in enumerate(keep):
            for j, c in enumerate(r[2]):
                if np.isfinite(c):
                    ax_.text(j, i, f"{c:.2f}", ha="center", va="center", fontsize=8,
                             color="white" if abs(c - 1.) > .2 else "#1a1a1a")
        ax_.set_yticks(range(len(keep)), [f"{r[1][:38]}  ({100 * r[0]:.0f}%)" for r in keep], fontsize=8)
        ax_.set_xticks(range(len(eras)), [f"{lo}-{hi}" for lo, hi in eras], fontsize=9)
        ax_.set_title(f"CEC Level {'I' if lv == 1 else 'II'} (rows: share of breeders >= {100 * thr:.1f}%)", fontsize=10)
        ax_.tick_params(length=0)
        for s in ax_.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, fraction=.025, label="breeder-weighted Runge C (>1 net source; colour clipped .7-1.3)")
    fig.suptitle("Runge contribution by ecoregion and era", fontsize=12)
    fig.savefig(out_dir / "23b_runge_by_ecoregion.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    (out_dir / "23b_runge_by_ecoregion.json").write_text(json.dumps(out, indent=1) + "\n")
    return {"levels": [lv for lv, _, _ in levels]}


# ---- Source-sink classification panels 23c-23e (user, 2026-11-09) ----------------------------------------------------
# All three share runge_figure's eras, its non-pulse years, its C (sum breeder_contribution / sum input_adult per era) and
# its displayed cells (era-mean breeders >= 1e-4 x the densest cell), so a cell / era here is the same cell / era as 23.
RUNGE_ERAS = [(1966, 1993), (1994, 2009), (2010, 2025)]
NEAR1 = .05                      # |x - 1| <= NEAR1 is the "at replacement" class (23c-23e)
REGION_GROUPS = (("Great Plains", (9,)), ("ETF", (8,)), ("West", (7, 11, 6, 10, 13, 12)))   # CEC Level I codes


def _skip(out_dir, name, reason):
    """Never skip silently: write <name>.json with the reason and print it."""
    res = {"skipped": reason}
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[process-diag] {name} SKIPPED: {reason}", flush=True)
    return res


def _runge_eras(run_dir, eras=RUNGE_ERAS):
    """Per era: C, breeder-years (den), displayed mask, and lam_loc = the no-dispersal local breeder replacement at the
    actual density (budget local_breeder_replacement = (a Sa_local + j Sj_local) / a: next-year breeders if no bird moved,
    same numerator structure and denominator as C; breeder-weighted over the era). Returns (z, list of dicts) or (None, reason).
    C - lam_loc is then the net effect of dispersal on a cell's breeders' next-year breeders (export success, journey and
    arrival survival, relief from crowding) -- the whole of the Runge-vs-local-lambda difference."""
    f = Path(run_dir) / "contribution_audit" / "annual_budget.npz"
    if not f.exists():
        return None, f"no {f} (run research/exp/run_contribution_audit.py)"
    z = np.load(f); yrs = z["years"]; res = []
    for lo, hi in eras:
        t = (yrs >= lo) & (yrs <= hi) & (z["pulse"].max(1) == 0)
        num, den = z["breeder_contribution"][t].sum(0), z["input_adult"][t].sum(0)
        C = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 1e-20)
        occ = den / max(t.sum(), 1) >= 1e-4 * np.nanmax(den / max(t.sum(), 1))
        ln = (np.nan_to_num(z["local_breeder_replacement"][t]) * z["input_adult"][t]).sum(0)
        lam_loc = np.divide(ln, den, out=np.full(ln.shape, np.nan), where=den > 1e-20)
        res.append(dict(era=(lo, hi), C=C, den=den, occ=occ & np.isfinite(C), lam_loc=lam_loc))
    return z, res


def _region_masks(dcfg, lr, lc):
    eco = _eco(dcfg, lr, lc)
    return [(nm, np.isin(eco, codes)) for nm, codes in REGION_GROUPS]


def _shares(mask_classes, occ, den):
    """{class: {breeders, cells}} shares among displayed cells (breeders first)."""
    n, w = max(int(occ.sum()), 1), max(float(den[occ].sum()), 1e-300)
    return {k: dict(breeders=float(den[m & occ].sum() / w), cells=float((m & occ).sum() / n)) for k, m in mask_classes.items()}


# Three realised classes (user, 2026-11-09 23:05): in a range at equilibrium realised replacement is ~1 by construction
# (fold-viable occupied cells: median C ~.98, lambda_loc ~.995, about half within +-.05), so a binary at 1 splits good
# habitat on tiny deviations. Classes: clear source > 1 + near, at replacement |x - 1| <= near, clear sink < 1 - near.
# One palette for 23c-23e; sink is purple, never the red panel 07 uses. Greys are neutral: at replacement (mid grey),
# habitat the fold rule says cannot hold a population (light grey, 23d), land too sparse to show (near white).
CLASS3 = (("source", "#e66101"), ("at_replacement", "#9e9e9e"), ("sink", "#5e3c99"))
NONVIABLE_COLOR, SPARSE_COLOR = "#d9d9d9", "#f3f3f3"
UP2, UP1, DOWN1, DOWN2 = "#08519c", "#6baed6", "#74c476", "#00441b"   # 23d/23e: higher / lower class (blue up, green down)


def _class3(v, near):
    """0 source, 1 at replacement, 2 sink (NaN where v is NaN)."""
    return np.where(np.isfinite(v), np.where(v > 1 + near, 0., np.where(v < 1 - near, 2., 1.)), np.nan)


def _class3_masks(v, near):
    k = _class3(v, near)
    return {nm: k == i for i, (nm, _) in enumerate(CLASS3)}


def _fmt_shares(sh, keys, abbrev):
    """'src .62 / at .30 / snk .08 (breeders); cells .21 / .50 / .29' -- breeders first."""
    b = " / ".join(f"{sh[k]['breeders']:.2f}" for k in keys); c = " / ".join(f"{sh[k]['cells']:.2f}" for k in keys)
    return f"{abbrev}: breeders {b}; cells {c}"


def _land_bg(ax_, shape, lr, lc):
    from matplotlib.colors import ListedColormap
    g = np.full(shape, np.nan); g[lr, lc] = 0.
    ax_.imshow(g, cmap=ListedColormap([SPARSE_COLOR]), vmin=-.5, vmax=.5, interpolation="nearest")


def _class3_legend(near, extra=()):
    import matplotlib.pyplot as plt
    lab = {"source": f"clear source  > {1 + near:.2f}", "at_replacement": f"at replacement  |x - 1| <= {near:.2f}",
           "sink": f"clear sink  < {1 - near:.2f}"}
    return [plt.Rectangle((0, 0), 1, 1, color=c, label=lab[k]) for k, c in CLASS3] + \
           [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in extra] + \
           [plt.Rectangle((0, 0), 1, 1, color=SPARSE_COLOR, label="land, too sparse to show")]


def lambda_era_fields(sim, years, rows, cols, out_dir, eras=RUNGE_ERAS):
    """Figure 07's source/sink rule (fold criterion, age_model_math.allee_viability: max_N F(N) clears replacement, on
    era-MEAN Sa/Sj/Fmax/K exactly as map_diagnostics.modern_viability) evaluated on each Runge era instead of the modern
    era alone, plus the era-mean fundamental lambda (fig 01a). Written to 23_lambda_era_fields.npz for 23d."""
    from src.vis.age_model_math import allee_viability, local_growth_lambda, era_mean
    lam_f = local_growth_lambda(sim["Sa_flat"], sim["Sj_flat"], sim["Fmax_flat"])
    out = dict(eras=np.array(eras), land_rows=np.asarray(rows), land_cols=np.asarray(cols))
    V, FV, LF, SUP, spans = [], [], [], [], []
    for era in eras:
        m = {k: era_mean(np.asarray(sim[k]), years, era) for k in ("Sa_flat", "Sj_flat", "Fmax_flat", "K_flat")}
        v = allee_viability(m["Sa_flat"][0], m["Sj_flat"][0], m["Fmax_flat"][0], m["K_flat"][0], np.asarray(sim["allee_gamma"]))
        V.append(v["viable"]); FV.append(v["fundamental_viable"]); SUP.append(v["suppression_at_K"])
        LF.append(era_mean(lam_f, years, era)[0]); spans.append(m["K_flat"][1])
    out.update(viable=np.array(V), fundamental_viable=np.array(FV), lam_fundamental=np.array(LF),
               suppression_at_K=np.array(SUP), spans=np.array(spans))
    np.savez_compressed(Path(out_dir) / "23_lambda_era_fields.npz", **out)
    return {"eras": [list(map(int, s)) for s in spans], "viable_share": [float(np.mean(v)) for v in V]}


def _savefig(fig, out_dir, name, **kw):
    """Save; on failure (file held open by a viewer) retry once, then write to a sibling <out_dir>_rerender folder."""
    import matplotlib.pyplot as plt
    p = Path(out_dir) / f"{name}.png"
    for attempt in (0, 1):
        try:
            fig.savefig(p, **kw); plt.close(fig); return str(p)
        except OSError as e:
            print(f"[process-diag] {name}: PNG write failed ({e!r}); {'retrying' if attempt == 0 else 'writing to sibling folder'}", flush=True)
    alt = Path(str(Path(out_dir)) + "_rerender"); alt.mkdir(exist_ok=True)
    fig.savefig(alt / f"{name}.png", **kw); plt.close(fig)
    return str(alt / f"{name}.png")


def runge_binary_figure(run_dir, dcfg, shape, out_dir, near=NEAR1):
    """23c (file name kept for continuity): Runge C in three realised classes -- clear source (C > 1 + near), at
    replacement (|C - 1| <= near), clear sink (C < 1 - near) -- same eras and cells as 23. Shares by breeders, then
    cells; the strict C > 1 split is kept in the json only."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    name = "23c_runge_binary"
    z, E = _runge_eras(run_dir)
    if z is None:
        return _skip(out_dir, name, E)
    lr, lc = z["land_rows"], z["land_cols"]; regs = _region_masks(dcfg, lr, lc)
    cmap = ListedColormap([c for _, c in CLASS3]); norm = BoundaryNorm([-.5, .5, 1.5, 2.5], 3)
    keys = [k for k, _ in CLASS3]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.9))
    out = dict(near_band=near, rule="three realised classes on Runge C; shares are of displayed cells (breeders first)")
    for a_, e in zip(ax, E):
        C, den, occ = e["C"], e["den"], e["occ"]
        g = np.full(shape, np.nan); g[lr, lc] = np.where(occ, _class3(C, near), np.nan)
        _land_bg(a_, shape, lr, lc); a_.imshow(g, cmap=cmap, norm=norm, interpolation="nearest"); a_.axis("off")
        k = f"{e['era'][0]}_{e['era'][1]}"
        sh = _shares(_class3_masks(C, near), occ, den)
        out[k] = dict(cells_shown=int(occ.sum()), classes=sh, strict=_shares({"source": C > 1, "sink": C <= 1}, occ, den),
                      regions={nm: dict(cells=int((m & occ).sum()), **_shares(_class3_masks(C, near), occ & m, den))
                               for nm, m in regs if (m & occ).any()})
        rg = "\n".join(_fmt_shares(v, keys, {"Great Plains": "GP"}.get(nm, nm)) for nm, v in out[k]["regions"].items())
        a_.set_title(f"{e['era'][0]}-{e['era'][1]}  (source / at repl. / sink)\n{_fmt_shares(sh, keys, 'all')}\n{rg}",
                     fontsize=9)
    fig.legend(handles=_class3_legend(near), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Runge contribution C in three realised classes (CEC Level I regions; GP = Great Plains)", fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, .95)); out["png"] = _savefig(fig, out_dir, name, dpi=130)
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    return {k: v["classes"] for k, v in out.items() if k[:2] in ("19", "20")}


def runge_vs_lambda_figure(run_dir, dcfg, shape, out_dir, near=NEAR1):
    """23d: Runge C vs the lambda-based measures, per era, on 23's displayed cells, three realised classes throughout.
    Row 1 -- habitat (potential) vs realised: figure 07's fold rule (a positive local equilibrium exists; max_N lambda(N)
    > 1 with no dispersal, on era-mean Sa/Sj/Fmax/K, 23_lambda_era_fields.npz) is the habitat classification. Cells it
    says cannot hold a population at all are neutral light grey; fold-viable cells are coloured by C's class.
    Row 2 -- C vs lambda_loc, the no-dispersal local breeder replacement at the actual density (see _runge_eras; same
    numerator structure, denominator and years as C, so a difference is dispersal alone). Same class: the class colour;
    different class: blue where C's class is higher than lambda_loc's (dispersal lifts the cell), green where lower."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    name = "23d_runge_vs_lambda"
    z, E = _runge_eras(run_dir)
    if z is None:
        return _skip(out_dir, name, E)
    ff = Path(out_dir) / "23_lambda_era_fields.npz"
    if not ff.exists():
        return _skip(out_dir, name, f"no {ff} (written by process_diagnostics.lambda_era_fields from the reconstructed sim; "
                                    "render_runge.py builds it when missing)")
    L = np.load(ff); lr, lc = z["land_rows"], z["land_cols"]
    if [tuple(map(int, s)) for s in L["eras"]] != [e["era"] for e in E]:
        return _skip(out_dir, name, f"era mismatch: fields {L['eras'].tolist()} vs Runge {[e['era'] for e in E]}")
    gv = np.full(shape, np.nan)
    def to_budget(arr):                                   # fields are in the sim's land order; re-index to the budget's
        g = gv.copy(); g[L["land_rows"], L["land_cols"]] = arr; return g[lr, lc]
    regs = _region_masks(dcfg, lr, lc); keys = [k for k, _ in CLASS3]
    # codes: 0-2 C class (row 1) / agreed class (row 2); 3 fold non-viable; 4 C class higher; 5 C class lower
    cmap = ListedColormap([c for _, c in CLASS3] + [NONVIABLE_COLOR, UP2, DOWN2]); norm = BoundaryNorm(np.arange(-.5, 6.5), 6)
    fig, ax = plt.subplots(2, 3, figsize=(18, 12.6)); out = dict(near_band=near)
    for j, e in enumerate(E):
        C, den, occ = e["C"], e["den"], e["occ"]; k = f"{e['era'][0]}_{e['era'][1]}"
        kC = _class3(C, near)
        # row 1: habitat vs realised
        viable = to_budget(L["viable"][j].astype(float)) > .5
        code = np.where(viable, kC, 3.)
        g = np.full(shape, np.nan); g[lr, lc] = np.where(occ, code, np.nan)
        a_ = ax[0, j]; _land_bg(a_, shape, lr, lc); a_.imshow(g, cmap=cmap, norm=norm, interpolation="nearest"); a_.axis("off")
        cm = _class3_masks(C, near)
        sh_all = _shares({"fold_viable": viable, "fold_nonviable": ~viable}, occ, den)
        sh_v = _shares(cm, occ & viable, den)                 # C classes WITHIN fold-viable habitat
        sh_n = _shares(cm, occ & ~viable, den)
        d1 = dict(habitat=sh_all, C_classes_within_viable=sh_v, C_classes_within_nonviable=sh_n,
                  regions={nm: dict(habitat=_shares({"fold_viable": viable}, occ & m, den)["fold_viable"],
                                    C_classes_within_viable=_shares(cm, occ & m & viable, den))
                           for nm, m in regs if (m & occ & viable).any()})
        out.setdefault("fold", {})[k] = d1
        rg = "\n".join(_fmt_shares(v["C_classes_within_viable"], keys, {"Great Plains": "GP"}.get(nm, nm)) for nm, v in d1["regions"].items())
        a_.set_title(f"{e['era'][0]}-{e['era'][1]}: fold-viable habitat holds {sh_all['fold_viable']['breeders']:.2f} of breeders "
                     f"({sh_all['fold_viable']['cells']:.2f} of cells)\nC within viable habitat (source / at repl. / sink)\n"
                     f"{_fmt_shares(sh_v, keys, 'all')}\n{rg}", fontsize=8.5)
        # row 2: C vs lambda_loc
        kL = _class3(e["lam_loc"], near)
        same = kC == kL
        code = np.where(same, kC, np.where(kC < kL, 4., 5.))   # lower code = higher class (0 source)
        code = np.where(viable, code, 3.)                      # same habitat mask as row 1 (stats below use all cells)
        g = np.full(shape, np.nan); g[lr, lc] = np.where(occ, code, np.nan)
        b_ = ax[1, j]; _land_bg(b_, shape, lr, lc); b_.imshow(g, cmap=cmap, norm=norm, interpolation="nearest"); b_.axis("off")
        lm = _class3_masks(e["lam_loc"], near)
        cross = {f"C_{a}__lam_{b}": cm[a] & lm[b] for a in keys for b in keys}
        bw = lambda v, m: float(np.nansum(v[m] * den[m]) / den[m].sum())
        d2 = dict(C_classes=_shares(cm, occ, den), lam_classes=_shares(lm, occ, den),
                  same_class=_shares({"s": same}, occ, den)["s"],
                  same_class_within_viable=_shares({"s": same}, occ & viable, den)["s"], C_higher=_shares({"s": kC < kL}, occ, den)["s"],
                  C_lower=_shares({"s": kC > kL}, occ, den)["s"], cross=_shares(cross, occ, den),
                  breeder_weighted={nm: dict(C=bw(C, m), lam_loc=bw(e["lam_loc"], m), C_minus_lam_loc=bw(C - e["lam_loc"], m))
                                    for nm, m in [("all", occ)] + [(nm, occ & m) for nm, m in regs] if (m & occ).any()})
        out.setdefault("lam_loc", {})[k] = d2
        b_.set_title(f"{e['era'][0]}-{e['era'][1]}: same class {d2['same_class']['breeders']:.2f} of breeders "
                     f"({d2['same_class']['cells']:.2f} of cells); in viable habitat "
                     f"{d2['same_class_within_viable']['breeders']:.2f} ({d2['same_class_within_viable']['cells']:.2f})\n"
                     f"C higher {d2['C_higher']['breeders']:.2f} / lower "
                     f"{d2['C_lower']['breeders']:.2f} of breeders; weighted C − λ_loc {d2['breeder_weighted']['all']['C_minus_lam_loc']:+.3f}\n"
                     f"{_fmt_shares(d2['C_classes'], keys, 'C')}\n{_fmt_shares(d2['lam_classes'], keys, 'λ_loc')}", fontsize=8.5)
    ax[0, 0].text(-.03, .5, "habitat (fig 07 fold rule) vs realised C", transform=ax[0, 0].transAxes, rotation=90,
                  ha="right", va="center", fontsize=10)
    ax[1, 0].text(-.03, .5, "C vs λ_loc (no-dispersal local breeder replacement)", transform=ax[1, 0].transAxes, rotation=90,
                  ha="right", va="center", fontsize=10)
    fig.legend(handles=_class3_legend(near, extra=((NONVIABLE_COLOR, "habitat cannot hold a population (fold rule)"),
                                                   (UP2, "C class above λ_loc class (row 2)"),
                                                   (DOWN2, "C class below λ_loc class (row 2)"))),
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Runge contribution C vs λ-based measures, three realised classes (row 2: agreeing cells coloured by their "
                 "shared class;\nrow 2 class shares are of all shown cells, the map greys non-viable habitat as row 1)", fontsize=11.5)
    fig.tight_layout(rect=(.02, .06, 1, .96)); out["png"] = _savefig(fig, out_dir, name, dpi=130)
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    return {"fold": {k: v["C_classes_within_viable"] for k, v in out["fold"].items()},
            "lam_loc_same_class": {k: v["same_class"] for k, v in out["lam_loc"].items()}}


def runge_era_change_figure(run_dir, dcfg, shape, out_dir, near=NEAR1):
    """23e: between-era change among the three realised C classes (the near-1 band is the at-replacement class, so the
    old robust/fragile split is folded in: a one-step move enters or leaves 'at replacement', a two-step move jumps
    source <-> sink). Top: transitions for 1966-93 -> 1994-2009 and 1994-2009 -> 2010-25 on cells shown in both eras.
    Bottom: continuous change in C over the same pairs."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
    name = "23e_runge_era_change"
    z, E = _runge_eras(run_dir)
    if z is None:
        return _skip(out_dir, name, E)
    lr, lc = z["land_rows"], z["land_cols"]; regs = _region_masks(dcfg, lr, lc); keys = [k for k, _ in CLASS3]
    cols = [c for _, c in CLASS3] + [UP1, UP2, DOWN1, DOWN2, "#4d4d4d", "#fee391"]
    labs = ["stayed source", "stayed at replacement", "stayed sink", "up one class (into / out of at-replacement)",
            "up two: sink -> source", "down one class", "down two: source -> sink", "dropped below display", "newly shown"]
    cmap = ListedColormap(cols); norm = BoundaryNorm(np.arange(-.5, 9.5), 9)
    fig, ax = plt.subplots(2, 2, figsize=(14, 11.4)); out = dict(near_band=near)
    for j, (e0, e1) in enumerate(zip(E[:-1], E[1:])):
        both = e0["occ"] & e1["occ"]
        k0, k1 = _class3(e0["C"], near), _class3(e1["C"], near); step = k0 - k1    # > 0: moved toward source
        code = np.where(both, np.select([step == 0, step == 1, step == 2, step == -1, step == -2],
                                        [k0, 3., 4., 5., 6.], np.nan), np.nan)
        code = np.where(e0["occ"] & ~e1["occ"], 7., np.where(~e0["occ"] & e1["occ"], 8., code))
        g = np.full(shape, np.nan); g[lr, lc] = code
        a_ = ax[0, j]; _land_bg(a_, shape, lr, lc); a_.imshow(g, cmap=cmap, norm=norm, interpolation="nearest"); a_.axis("off")
        k = f"{e0['era'][0]}_{e0['era'][1]}__{e1['era'][0]}_{e1['era'][1]}"
        w = e1["den"]                                     # breeder weight: later era
        m0, m1 = _class3_masks(e0["C"], near), _class3_masks(e1["C"], near)
        trans = {f"{a}->{b}": both & m0[a] & m1[b] for a in keys for b in keys}
        moves = {"stayed": both & (step == 0), "up1": both & (step == 1), "up2": both & (step == 2),
                 "down1": both & (step == -1), "down2": both & (step == -2)}
        def summ(mask):
            return dict(cells=int(mask.sum()), transitions_breeders_later_era=_shares(trans, mask, w),
                        transition_counts={t: int((v & mask).sum()) for t, v in trans.items()},
                        moves_breeders_later_era=_shares(moves, mask, w),
                        dC_breeder_weighted=float(np.sum((e1["C"] - e0["C"])[mask] * w[mask]) / w[mask].sum()))
        reg_out = {nm: summ(both & m) for nm, m in regs if (both & m).any()}
        out[k] = dict(summ(both), dropped=int((e0["occ"] & ~e1["occ"]).sum()), new=int((~e0["occ"] & e1["occ"]).sum()),
                      regions=reg_out)
        mv = lambda s: " ".join(f"{t} {s['moves_breeders_later_era'][t]['breeders']:.2f}" for t in ("up1", "up2", "down1", "down2"))
        a_.set_title(f"{e0['era'][0]}-{e0['era'][1]} -> {e1['era'][0]}-{e1['era'][1]}  ({both.sum()} cells in both)\n"
                     f"share of later-era breeders that moved class:\nall: {mv(out[k])}\n"
                     + "\n".join(f"{ {'Great Plains': 'GP'}.get(nm, nm)}: {mv(v)}" for nm, v in reg_out.items()), fontsize=8.5)
        dC = np.where(both, e1["C"] - e0["C"], np.nan)
        g = np.full(shape, np.nan); g[lr, lc] = dC
        lim = max(float(np.nanpercentile(np.abs(dC), 98)), .02)
        b_ = ax[1, j]; _land_bg(b_, shape, lr, lc)
        im = b_.imshow(g, cmap="PuOr_r", norm=TwoSlopeNorm(0., -lim, lim), interpolation="nearest"); b_.axis("off")
        fig.colorbar(im, cax=b_.inset_axes([1.0, .1, .03, .8]), label="ΔC (later − earlier; orange up, purple down)")
        b_.set_title(f"ΔC {e0['era'][0]}-{e0['era'][1]} -> {e1['era'][0]}-{e1['era'][1]}; breeder-weighted ΔC "
                     f"{out[k]['dC_breeder_weighted']:+.3f}\n"
                     + "  ".join(f"{ {'Great Plains': 'GP'}.get(nm, nm)} {v['dC_breeder_weighted']:+.3f}" for nm, v in reg_out.items()),
                     fontsize=9.5)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in zip(cols, labs)]
               + [plt.Rectangle((0, 0), 1, 1, color=SPARSE_COLOR, label="land, too sparse to show")],
               loc="center", bbox_to_anchor=(.5, .455), ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle(f"Runge C between eras: moves among source (> {1 + near:.2f}) / at replacement / sink (< {1 - near:.2f}), and ΔC",
                 fontsize=11.5)
    fig.subplots_adjust(left=.02, right=.90, top=.86, bottom=.02, wspace=.12, hspace=.5)
    out["png"] = _savefig(fig, out_dir, name, dpi=130)
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    return {k: v["moves_breeders_later_era"] for k, v in out.items() if "__" in k}



def model_mean_count(sim, data, cfg, run_dir=None):
    """Per-row expected count as the model's MEAN (not median-route) count: rows on fitted routes get the Laplace
    posterior-variance Jensen factor exp(var/2); rows on routes with no training data are drawn at the MEAN route,
    mu0 exp(sigma^2 / 2). Returns (mean_count, sigma) or (None, None) when the model has no observer effect.
    Shared by fig 04 (map_diagnostics.plot_fit_diagnostics) and 04b."""
    if "expected_obs_before_observer" not in sim or "obs_obsroute_idx" not in data:
        return None, None
    spec = ((cfg.get("population_model", {}) or {}).get("observation", {}) or {}).get("observer_effect", {}) or {}
    sigma = float(np.ravel(np.asarray(sim["latents"].get("observer_route_sigma", spec.get("sigma_u", 0.))))[0])
    if run_dir is not None and (Path(run_dir) / "laplace_route_sigma.json").exists():
        sigma = float(json.load(open(Path(run_dir) / "laplace_route_sigma.json"))["sigma"])
    y = np.asarray(data["observed_results"], float); w = np.asarray(data.get("obs_weight", np.ones(y.size)), float)
    mu = np.asarray(sim["expected_obs"], float); mu0 = np.asarray(sim["expected_obs_before_observer"], float)
    phi = np.asarray(sim["obs_concentration"], float); idx = np.asarray(data["obs_obsroute_idx"])
    train = (w > 0) & np.isfinite(y)
    n = int(idx.max()) + 1; info = np.zeros(n)
    on = (idx >= 0) & train
    np.add.at(info, idx[on], (w * (np.where(train, y, 0.) + phi) * mu * phi / (mu + phi) ** 2)[on])
    seen = np.zeros(n, bool); seen[idx[on]] = True
    var = sigma ** 2 / (1. + sigma ** 2 * info)
    corr = mu.copy()
    s = (idx >= 0) & seen[np.maximum(idx, 0)]
    corr[s] = mu[s] * np.exp(.5 * var[idx[s]])
    u = (idx >= 0) & ~seen[np.maximum(idx, 0)]
    corr[u] = mu0[u] * np.exp(.5 * sigma ** 2)
    return corr, sigma


def corrected_fitted_mean(sim, data, cfg, dcfg, years, out_dir, run_dir=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if "expected_obs_before_observer" not in sim or "obs_obsroute_idx" not in data:
        return {"skipped": "no observer effect in this model"}
    # Laplace-marginal fits estimate sigma outside the model's sites (laplace_route_sigma.json beside the checkpoint).
    # Per-route information is the OBSERVED NB2 information on the log-mean scale, (y + phi) mu phi / (mu + phi)^2: the
    # expected (Fisher) form understates it on high-count routes and over-corrects (checked vs the exact Laplace curvature
    # of research/exp/invasion_sandbox/fitted_mean_split.py).
    corr, sigma = model_mean_count(sim, data, cfg, run_dir)
    y = np.asarray(data["observed_results"], float); w = np.asarray(data.get("obs_weight", np.ones(y.size)), float)
    mu = np.asarray(sim["expected_obs"], float); idx = np.asarray(data["obs_obsroute_idx"])
    yrs = np.asarray(years).astype(int)[np.asarray(data["obs_time_indices"])]
    train = (w > 0) & np.isfinite(y)
    rows, cols = np.asarray(data["obs_rows"]), np.asarray(data["obs_cols"])
    eco = _eco(dcfg, rows, cols)
    ok = np.isfinite(y) & (idx >= 0)
    regs = [("all", np.ones(y.size, bool))] + _eco_regions(eco, (ok & train & (yrs >= 1966)).astype(float), min_n=300)
    fig, ax = _panel_grid(len(regs)); out = {}
    for a_, (reg, mreg) in zip(ax, regs):
        m = ok & mreg & (yrs >= 1966)
        ys = np.unique(yrs[m])
        f = lambda v: np.array([v[m & (yrs == t)].mean() for t in ys])
        a_.plot(ys, f(y), color="k", label="observed"); a_.plot(ys, f(mu), color="#d95f0e", ls="--", label="fig 04 (median route)")
        a_.plot(ys, f(corr), color="#2166ac", label="model mean count (corrected)"); a_.set_title(reg); a_.set_xlabel("year")
        out[reg] = dict(obs_2019=float(f(y)[ys == 2019][0]) if (ys == 2019).any() else None,
                        model_2019=float(f(corr)[ys == 2019][0]) if (ys == 2019).any() else None,
                        obs_2025=float(f(y)[ys == ys.max()][0]), model_2025=float(f(corr)[ys == ys.max()][0]))
    ax[0].legend(fontsize=7); ax[0].set_ylabel("mean BBS count per route-year")
    # data-only: within observer x route paired trends by region (ratio of means, 2016-19 -> 2021-25)
    txt = []
    for reg, mreg in regs[1:]:
        m = ok & mreg
        A_, B_ = m & (yrs >= 2016) & (yrs <= 2019), m & (yrs >= 2021) & (yrs <= 2025)
        both = np.intersect1d(np.unique(idx[A_]), np.unique(idx[B_]))
        if both.size:
            ma = np.array([y[A_ & (idx == k)].mean() for k in both]); mb = np.array([y[B_ & (idx == k)].mean() for k in both])
            out[reg]["within_observer_ratio_2016_19_to_2021_25"] = float(mb.sum() / max(ma.sum(), 1e-9)); txt.append(f"{reg} x{mb.sum() / max(ma.sum(), 1e-9):.2f}")
    fig.suptitle("Fitted mean as the model's MEAN count (Jensen + unseen routes at the mean route), by CEC Level I ecoregion\n"
                 "within-observer x route 2016-19 -> 2021-25: " + ", ".join(txt), fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / "04b_corrected_fitted_mean.png", dpi=130); plt.close(fig)
    out["sigma_used"] = sigma
    return out


def run_process_diagnostics(sim, data, cfg, dcfg, years, rows, cols, shape, out_dir, run_dir=None, repo_root=None):
    """Runs every process diagnostic; each failure or missing input is recorded, never raised."""
    out_dir = Path(out_dir); repo_root = Path(repo_root or Path(__file__).resolve().parents[2])
    windows = repo_root / "config" / "validation" / "establishment_windows.json"
    jobs = {"establishment": lambda: establishment_figures(sim, data, dcfg, years, rows, cols, shape, out_dir, windows),
            "invisible_band": lambda: invisible_band(sim, data, dcfg, years, rows, cols, out_dir),
            "cbc_presence": lambda: cbc_presence(sim, data, cfg, dcfg, years, rows, cols, shape, out_dir),
            "runge": lambda: runge_figure(run_dir, dcfg, shape, out_dir) if run_dir else {"skipped": "no run_dir"},
            "runge_regions": lambda: runge_regions_figure(run_dir, dcfg, out_dir) if run_dir else {"skipped": "no run_dir"},
            "lambda_era_fields": lambda: lambda_era_fields(sim, years, rows, cols, out_dir),
            "runge_binary": lambda: runge_binary_figure(run_dir, dcfg, shape, out_dir) if run_dir else _skip(out_dir, "23c_runge_binary", "no run_dir"),
            "runge_vs_lambda": lambda: runge_vs_lambda_figure(run_dir, dcfg, shape, out_dir) if run_dir else _skip(out_dir, "23d_runge_vs_lambda", "no run_dir"),
            "runge_era_change": lambda: runge_era_change_figure(run_dir, dcfg, shape, out_dir) if run_dir else _skip(out_dir, "23e_runge_era_change", "no run_dir"),
            "corrected_fitted_mean": lambda: corrected_fitted_mean(sim, data, cfg, dcfg, years, out_dir, run_dir)}
    res = {}
    for k, f in jobs.items():
        try:
            res[k] = f()
        except Exception as e:  # diagnostics never block the suite
            res[k] = {"error": repr(e)}
        print(f"[process-diag] {k}: {'skipped' if 'skipped' in res[k] else ('ERROR ' + res[k]['error'] if 'error' in res[k] else 'ok')}", flush=True)
    return res
