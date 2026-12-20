import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
anchor = "# ================================================================== ed3a (22): early-CBC presences"
assert s.count(anchor) == 1
blk = '''# ---- SI: observation-scale calibration (house style; old ED2a left panel)
if want('ed2_lean'):
    lo_ = np.log1p(y); lp_ = np.log1p(np.median(MU, 0))
    fig, ax = plt.subplots(figsize=(F.W1, 72 * F.MM)); fig.subplots_adjust(left=.16, right=.84, bottom=.14, top=.97)
    hb = ax.hexbin(lo_, lp_, gridsize=(50, 38), bins='log', mincnt=1, cmap=F.sequential(), linewidths=0)
    lim = float(max(np.nanmax(lo_), np.nanmax(lp_))) * 1.02
    ax.plot([0, lim], [0, lim], color=F.MUTED, lw=.7, ls=(0, (3, 2)), zorder=3)
    ed_ = np.unique(np.nanpercentile(lo_, np.linspace(0, 100, 11))); wh = np.clip(np.digitize(lo_, ed_[1:-1]), 0, ed_.size - 2)
    bb = [b for b in range(ed_.size - 1) if (wh == b).sum() >= 5]
    ct = [.5 * (ed_[b] + ed_[b + 1]) for b in bb]
    md_ = [np.median(lp_[wh == b]) for b in bb]; q1_ = [np.percentile(lp_[wh == b], 25) for b in bb]; q3_ = [np.percentile(lp_[wh == b], 75) for b in bb]
    ax.fill_between(ct, q1_, q3_, color='#111111', alpha=.15, lw=0, zorder=4)
    ax.plot(ct, md_, color='#111111', lw=1.0, marker='o', ms=2.5, zorder=5, label='median fitted value per decile of the observed count')
    rm = float(np.sqrt(np.mean((lp_ - lo_) ** 2))); rr_ = float(np.corrcoef(lo_, lp_)[0, 1])
    ax.text(.97, .03, f"RMSE {rm:.3f}" + chr(10) + f"r = {rr_:.3f}" + chr(10) + f"n = {len(y):,}", transform=ax.transAxes, ha='right', va='bottom', fontsize=5.2, color=F.MUTED)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal'); ax.set_xlabel('log(1 + observed BBS count)'); ax.set_ylabel('log(1 + fitted count)')
    ax.legend(frameon=False, fontsize=4.8, loc='upper left')
    F.cbar(fig, hb, ax.inset_axes([1.04, .1, .04, .8]), 'Route-years per hexagon', None, orientation='vertical')
    F.save(fig, 'S_bbs_calibration', ("**Supplementary Fig. | Observation-scale calibration of the Breeding Bird Survey fit.** Observed against fitted count per route-year on log(1 + count) scales; "
           "the fitted value is the median-route expectation conditional on the fitted route effects. Shading, route-years per hexagon (log scale); dashed, 1:1. Black line, median fitted value "
           "within each decile of the observed count, with the interquartile band. RMSE and correlation on the log(1 + count) scale. Best fit; provisional (no posterior intervals)." + chr(10)),
           a, dict(log1p_rmse=rm, log1p_correlation=rr_, n=int(len(y))))

'''
s = s.replace(anchor, blk + anchor)
open(p, 'w', encoding='utf-8').write(s); print('ok')
