# ================================================================== lean Fig. 3 (BBS by Level II + establishment scatter) and ED BBS Level II
if want('fig3_lean'):
    import matplotlib.colors as _mc
    F.style()
    L2M = json.loads(str(mf['l2meta']))
    Ny_, Nx_ = SHAPE; g1 = np.zeros(Ny_ * Nx_, int); g2 = np.zeros(Ny_ * Nx_, int)
    g1[rows * Nx_ + cols] = l1; g2[rows * Nx_ + cols] = l2
    orr, occ_ = np.asarray(DATA['obs_rows']), np.asarray(DATA['obs_cols'])
    o1 = g1[orr * Nx_ + occ_]; o2 = g2[orr * Nx_ + occ_]
    wq_ = np.asarray(DATA['obs_weight'], float) if DATA.get('obs_weight') is not None else np.ones(y.size)
    trn = (wq_ > 0) & np.isfinite(y); ok3 = np.isfinite(y) & (idx >= 0) & (oyr >= 1966)
    byr = np.arange(1966, int(yrs.max()) + 1); nb = len(byr)
    mu_, mu0_, phi_ = MU[0], MU0[0], np.broadcast_to(PHI[0], MU[0].shape)
    on_ = (idx >= 0) & trn
    info_ = np.zeros(nroute); np.add.at(info_, idx[on_], (wq_ * (np.where(trn, y, 0.) + phi_) * mu_ * phi_ / (mu_ + phi_) ** 2)[on_])
    seen_ = np.zeros(nroute, bool); seen_[idx[on_]] = True
    sdr = np.where(seen_, np.sqrt(1. / (1. + info_)), 1.)
    base_ = np.where(seen_[np.maximum(idx, 0)], mu_, mu0_); corr_ = base_ * np.exp(.5 * sdr[np.maximum(idx, 0)] ** 2)
    rng_ = np.random.default_rng(20261208); reps_ = []
    for _r in range(20):
        u_ = rng_.normal(0., 1., nroute) * sdr
        reps_.append(rng_.poisson(rng_.gamma(phi_, base_ * np.exp(u_[np.maximum(idx, 0)]) / phi_)).astype(float))
    def agg(code_arr, ncode):
        gi_ = np.where(ok3, code_arr * nb + (oyr - 1966), -1); k_ = gi_ >= 0
        cnt_ = np.bincount(gi_[k_], minlength=ncode * nb).reshape(ncode, nb)
        f = lambda v: np.bincount(gi_[k_], weights=v[k_], minlength=ncode * nb).reshape(ncode, nb) / np.maximum(cnt_, 1)
        return cnt_, f(np.where(ok3, y, 0.)), f(corr_), np.stack([f(r_) for r_ in reps_])
    # parity with the cached Level I series
    c1, ob1, m1, r1 = agg(o1, 16)
    print('parity L1: obs max|diff|', float(np.nanmax(np.abs(ob1 - mf['bbs_obs_mean']))), 'mean max rel diff',
          float(np.nanmax(np.abs(m1 - D.stack('bbs_mean')[0]) / np.maximum(D.stack('bbs_mean')[0], 1e-9))), flush=True)
    l2codes = sorted(set(int(k) for k in np.unique(o2[ok3])))
    NC = max(l2codes) + 1
    c2, ob2, m2, r2 = agg(o2, NC)
    lo2, hi2 = np.quantile(r2, .05, 0), np.quantile(r2, .95, 0)
    L1COL = {8: F.REG_COL['Eastern Temperate Forests'], 9: F.REG_COL['Great Plains']}
    L1NAME = {5: 'Northern Forests', 6: 'Northwestern Forested Mountains', 7: 'Marine West Coast Forest', 8: 'Eastern Temperate Forests',
              9: 'Great Plains', 10: 'North American Deserts', 11: 'Mediterranean California', 12: 'Southern Semiarid Highlands', 13: 'Temperate Sierras'}
    def meta2(k):
        m_ = L2M.get(str(k), {}); return m_.get('code', '?'), F.l2_name(m_) if m_ else str(k), int(m_.get('l1', 0)) if m_ else 0
    summ = {}
    for k in l2codes:
        okk = c2[k] >= 10
        if okk.sum() == 0:
            continue
        cov = float(np.mean((ob2[k][okk] >= lo2[k][okk]) & (ob2[k][okk] <= hi2[k][okk])))
        code_, nm_, l1_ = meta2(k)
        summ[k] = dict(code=code_, name=nm_, l1=l1_, years_ge10=int(okk.sum()), median_routes=float(np.median(c2[k][okk])), coverage90=cov,
                       first_year=int(byr[okk][0]), peak_obs_year=int(byr[okk][np.argmax(ob2[k][okk])]),
                       corr=float(np.corrcoef(ob2[k][okk], m2[k][okk])[0, 1]) if okk.sum() > 2 else None)
    for k, v in sorted(summ.items(), key=lambda kv: kv[1]['code']):
        print('L2', v['code'], v['name'][:38].ljust(38), 'L1', v['l1'], 'yrs>=10', v['years_ge10'], 'med routes %.0f' % v['median_routes'],
              'cov90 %.2f' % v['coverage90'], 'first', v['first_year'], 'peak', v['peak_obs_year'], 'r %.2f' % (v['corr'] or np.nan), flush=True)

    def draw2(ax, k, ylab=False, title_size=5.8):
        okk = c2[k] >= 10; code_, nm_, l1_ = meta2(k)
        ax.fill_between(byr[okk], lo2[k][okk], hi2[k][okk], color=F.BLUE[2], alpha=.45, lw=0, label='predictive band (20 replicates)')
        ax.plot(byr[okk], m2[k][okk], color=F.BLUE[5], lw=.9, label='model mean')
        ax.plot(byr[okk], ob2[k][okk], 'o', ms=1.3, color=F.INK, mew=0, label='observed')
        ax.set_title(f'{code_} {nm_}', fontsize=title_size, pad=1.5, loc='left', color=L1COL.get(l1_, F.INK))
        ax.set_xlim(1966, int(byr.max())); ax.set_xticks([1970, 1990, 2010]); ax.set_ylim(bottom=0)
        ax.grid(axis='y', color=F.GRID, lw=.35); ax.set_axisbelow(True); ax.tick_params(labelsize=5)
        if ylab:
            ax.set_ylabel('Mean count per route', fontsize=5.3)

    PICK = [int(s) for s in os.environ.get('FIG3_PICK', '').split(',') if s] or \
           [k for c_ in ('8.1', '8.3', '9.2', '9.4') for k in summ if summ[k]['code'] == c_]
    fig3 = plt.figure(figsize=(F.W2, 80 * F.MM))
    g3 = fig3.add_gridspec(1, 2, width_ratios=[2, 1], left=.06, right=.985, top=.88, bottom=.11, wspace=.22)
    ga = g3[0].subgridspec(2, 2, wspace=.25, hspace=.45)
    for i, k in enumerate(PICK):
        ax = fig3.add_subplot(ga[i // 2, i % 2]); draw2(ax, k, ylab=i % 2 == 0)
        if i == 0:
            ax.text(-.3, 1.17, 'a', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
            ax.legend(loc='lower left', bbox_to_anchor=(-.05, 1.13), ncol=3, frameon=False, fontsize=5.2, handlelength=1.3, columnspacing=1.)
    # b: establishment scatter
    states_ = [str(s) for s in mf['states']]; smeta_ = json.loads(str(mf['states_meta']))
    EST_ = D.stack('est_state').astype(float); EST_[EST_ < 0] = np.nan; estm = np.nanmedian(EST_, 0)
    brd = np.array([m_['breed'] for m_ in smeta_], float); okb = np.isfinite(brd) & np.isfinite(estm)
    dif = estm[okb] - brd[okb]
    axE = fig3.add_subplot(g3[1]); lo_, hi_ = 1950, 1995
    axE.plot([lo_, hi_], [lo_, hi_], color=F.MUTED, lw=.6, ls=(0, (3, 2)), zorder=1)
    axE.scatter(brd[okb], estm[okb], s=9, color=F.BLUE[4], edgecolor='white', lw=.3, zorder=3)
    axE.set_xlim(lo_, hi_); axE.set_ylim(lo_, hi_); axE.set_aspect('equal')
    axE.set_xlabel('Documented first breeding year'); axE.set_ylabel('Model establishment year')
    axE.grid(color=F.GRID, lw=.35); axE.set_axisbelow(True)
    axE.text(.04, .96, f'{okb.sum()} states and provinces' + chr(10) + f'median difference {np.median(dif):+.0f} yr' + chr(10) +
             f'mean absolute difference {np.mean(np.abs(dif)):.1f} yr', transform=axE.transAxes, fontsize=5, va='top', color=F.INK2)
    axE.text(-.28, 1.05, 'b', transform=axE.transAxes, fontsize=8, fontweight='bold', va='bottom')
    within5 = float(np.mean(np.abs(dif) <= 5))
    rec3 = dict(picks={summ[k]['code']: summ[k] for k in PICK}, establishment=dict(n=int(okb.sum()), median_diff=float(np.median(dif)),
                mean_abs_diff=float(np.mean(np.abs(dif))), share_within_5yr=within5,
                per_state={states_[i]: dict(breed=float(brd[i]), model=float(estm[i])) for i in np.flatnonzero(okb)}))
    nm_ = lambda k: f"{summ[k]['code']} {summ[k]['name']}"
    cap3 = ("**Fig. 3 | The model reproduces a century of records.** **a**, Mean Breeding Bird Survey count per route, 1966–" + str(int(byr.max())) +
            ", in four CEC Level II ecoregions: " + ', '.join(nm_(k) for k in PICK) + " (titles colored by Level I region: Eastern Temperate Forests, orange; Great Plains, blue). "
            "Points, observed; line, the model's mean count at the same route-years (route effects integrated over their conditional variance; routes without training data at the mean route); "
            "band, 5–95% range of 20 predictive replicates drawing route effects and count noise (best fit, so no parameter uncertainty). Region-years with fewer than 10 routes are omitted. "
            "**b**, Year the model's House Finch population establishes in each eastern state or province (mated fraction sustained above one half) against the documented first breeding year; "
            f"dashed, 1:1. Median difference {np.median(dif):+.0f} years, mean absolute difference {np.mean(np.abs(dif)):.1f} years; {within5:.0%} within 5 years. "
            "Best fit; provisional (no posterior intervals)." + chr(10))
    F.save(fig3, 'fig3_century_fit', cap3, a, rec3)

    # ---- ED: every Level II ecoregion passing the 10-route rule (at least 10 qualifying years), grouped by Level I
    ED2L = [k for k in summ if summ[k]['years_ge10'] >= 10]
    ED2L.sort(key=lambda k: ({9: 0, 8: 1}.get(summ[k]['l1'], 2), summ[k]['l1'], summ[k]['code']))
    nc_ = 5; nr_ = int(np.ceil(len(ED2L) / nc_))
    figL = plt.figure(figsize=(F.W2, 31 * nr_ * F.MM + 12 * F.MM))
    gL = figL.add_gridspec(nr_, nc_, left=.06, right=.99, top=1 - 10 / (31 * nr_ + 12), bottom=.04, wspace=.32, hspace=.62)
    for i, k in enumerate(ED2L):
        ax = figL.add_subplot(gL[i // nc_, i % nc_]); draw2(ax, k, ylab=i % nc_ == 0, title_size=4.8)
        ax.text(.98, .96, f"{summ[k]['coverage90']:.0%}", transform=ax.transAxes, fontsize=4.6, ha='right', va='top', color=F.MUTED)
        if i == 0:
            ax.legend(loc='lower left', bbox_to_anchor=(0, 1.2), ncol=3, frameon=False, fontsize=5.2, handlelength=1.3, columnspacing=1.)
    covs = [summ[k]['coverage90'] for k in ED2L]
    capL = ("**Extended Data Fig. | Breeding Bird Survey counts by Level II ecoregion.** As Fig. 3a, for every CEC Level II ecoregion with at least 10 years holding 10 or more routes "
            "(region-years with fewer than 10 routes omitted), grouped by Level I region (Great Plains, blue titles; Eastern Temperate Forests, orange; others, black). Each panel has its own y-axis. "
            "Number in the corner: share of plotted years whose observed mean lies inside the 5–95% predictive band. The band carries route and count noise only (best fit, no parameter "
            "uncertainty, no shared year-to-year shocks), so coverage below 90% is expected. Best fit; provisional (no posterior intervals)." + chr(10)
            + "<!-- coverage90 by Level II: " + '; '.join(f"{summ[k]['code']} {summ[k]['coverage90']:.2f} ({summ[k]['years_ge10']} yr, median {summ[k]['median_routes']:.0f} routes)" for k in ED2L)
            + f"; median {np.median(covs):.2f}, range {min(covs):.2f}-{max(covs):.2f} -->" + chr(10))
    F.save(figL, 'ed_bbs_level2', capL, a, dict(summary={summ[k]['code']: summ[k] for k in ED2L}))

