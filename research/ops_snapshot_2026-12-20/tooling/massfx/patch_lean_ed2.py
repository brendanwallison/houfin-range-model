import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
R("if want('ed2a_bbs_fit') or want('ed2b_bbs_fit_corrected_mean') or want('ed3a_early_cbc'):",
  "if want('ed2a_bbs_fit') or want('ed2b_bbs_fit_corrected_mean') or want('ed3a_early_cbc') or want('ed2_lean'):")
R("if want('ed2a_bbs_fit') or want('ed2b_bbs_fit_corrected_mean'):\n    from src.vis",
  "if want('ed2a_bbs_fit') or want('ed2b_bbs_fit_corrected_mean') or want('ed2_lean'):\n    from src.vis")
R("# ================================================================== ed3a (22): early-CBC presences",
'''# ================================================================== lean ED2 (house style): BBS counts, main regions + SI Level I panels
if want('ed2_lean'):
    from process_diagnostics import CEC_L1
    F.style()
    obm, cnt, by = mf['bbs_obs_mean'], mf['bbs_n'], mf['bbs_years']; ntr = mf['bbs_ntrain_eco']
    bm = D.stack('bbs_mean').astype(float)
    def pooled(codes):
        if codes is None:
            codes = list(range(cnt.shape[0]))
        c = cnt[codes]; cs = c.sum(0)
        return cs > 0, (obm[codes] * c).sum(0) / np.maximum(cs, 1), (bm[:, codes] * c[None]).sum(1) / np.maximum(cs, 1)
    def draw(ax, reg, codes, ylab=False):
        okk, ob, mm = pooled(codes); ys = by[okk]
        ax.plot(ys, ob[okk], color='#9a9a9a', lw=.9, label='observed')
        ax.plot(ys, np.median(mm[:, okk], 0), color='#111111', lw=1.0, label='model mean count')
        ax.set_title(reg, fontsize=6.5, loc='left'); ax.set_ylim(bottom=0); ax.set_xlim(1966, 2025)
        ax.grid(axis='y', color=F.GRID, lw=.35); ax.set_axisbelow(True)
        if ylab:
            ax.set_ylabel('Mean BBS count per route-year')
        r = np.corrcoef(ob[okk], np.median(mm[:, okk], 0))[0, 1]
        return dict(corr_obs_model=float(r), obs_2025=float(ob[okk][-1]), model_2025=float(np.median(mm[:, okk][:, -1])))
    MAIN = [('All routes', None), ('Great Plains', [9]), ('Eastern Temperate Forests', [8]), ('West', [6, 7, 10, 11, 12, 13])]
    fig, axs = plt.subplots(1, 4, figsize=(F.W2, 52 * F.MM), gridspec_kw=dict(wspace=.28, left=.07, right=.99, bottom=.16, top=.86))
    out = {}
    for j, (ax_, (reg, codes)) in enumerate(zip(axs, MAIN)):
        out[reg] = draw(ax_, reg, codes, j == 0); F.letter(ax_, 'abcd'[j], -.25, 1.04)
    axs[0].legend(frameon=False, fontsize=5, loc='upper left')
    capm = ("**Extended Data Fig. 2 | Breeding Bird Survey counts.** Mean count per route-year, 1966–2025, for all routes (a), the Great Plains (b), the Eastern Temperate Forests (c) "
            "and the West (d; CEC Level I ecoregions 6, 7, 10–13 pooled). Gray, observed; black, the model's mean count at the same route-years (route effects integrated over their "
            "conditional variance; routes without training data at the mean route; route SD fixed at 1). The other Level I ecoregions are in Supplementary Fig. (S_bbs_counts_L1). "
            "Best fit; provisional (no posterior intervals)." + chr(10))
    F.save(fig, 'ed2_bbs_counts', capm, a, out)
    regs = [(nm, [c]) for c, nm in CEC_L1.items() if c < len(ntr) and ntr[c] >= 300 and c not in (8, 9)]
    nc = 3; nr = int(np.ceil(len(regs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(F.W2, 48 * nr * F.MM), squeeze=False, gridspec_kw=dict(wspace=.25, hspace=.45, left=.07, right=.99, bottom=.08, top=.94)); axs = axs.ravel()
    for ax_ in axs[len(regs):]:
        ax_.axis('off')
    out2 = {}
    for j, (ax_, (reg, codes)) in enumerate(zip(axs, regs)):
        out2[reg] = draw(ax_, reg, codes, j % nc == 0); F.letter(ax_, 'abcdefghij'[j], -.2, 1.04)
    axs[0].legend(frameon=False, fontsize=5, loc='upper right')
    F.save(fig, 'S_bbs_counts_L1', ("**Supplementary Fig. | Breeding Bird Survey counts in the other Level I ecoregions.** As Extended Data Fig. 2, for each remaining CEC Level I "
           "ecoregion with at least 300 training route-years. Gray, observed; black, model mean count. Best fit; provisional (no posterior intervals)." + chr(10)), a, out2)

# ================================================================== ed3a (22): early-CBC presences''')
open(p, 'w', encoding='utf-8').write(s); print('ok')
