import os
D = os.path.dirname(os.path.abspath(__file__))
s = open(f'{D}/sink_table.py').read()
def rep(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, 1)
rep("import jax\n", "import jax\nfrom scipy.optimize import brentq\n")
rep("gam = float(np.asarray(x['allee_gamma'])); n50 = np.log(2.) / gam",
    "gam = float(np.asarray(x['allee_gamma'])); mf = lambda N: np.asarray(af.allee_mated_fraction(jnp.asarray(gam * np.asarray(N, float))))\n"
    "n50 = brentq(lambda N: float(mf(N)) - .5, 1e-9, 1.)  # TRUE n50 of the runtime form (k=3, per capita); ln2/gamma was 1.22x too high\n"
    "from src.model import age_fields as AFD; KMIN = float(AFD._FLOOR); log('n50', n50, 'Kmin', KMIN, 'Kmin/n50', KMIN / n50, 'mated(Kmin)', float(mf(KMIN)))\n"
    "NGRID = n50 * np.logspace(-2, 3, 61)")
rep("""    return np.asarray(aE)[np.asarray(lr), np.asarray(lc)]
""", """    return np.asarray(aE)[np.asarray(lr), np.asarray(lc)]


def gmax_closed(y1):
    \"\"\"max over N of one-year closed growth (a'+j')/(a+j) at y1 conditions, a:j at the cell's reference ratio, no noise.\"\"\"
    s1 = int(np.searchsorted(yrs, y1)); na, nj = np.asarray(states[1])[s1], np.asarray(states[2])[s1]
    tot = na + nj; wa = np.where(tot > 0, na / np.maximum(tot, 1e-300), 1.); wj = 1. - wa
    Rf = (np.asarray(states[3])[s1]) if has_res else None

    @jax.jit
    def g1(N):
        a = jnp.asarray(wa) * N * land; j = jnp.asarray(wj) * N * land
        sa, sj, f, k, c, move, diag, cs, _ = CB.pp_setup(af, x, ctx, s1, a, j, (jnp.asarray(Rf) * a) if has_res else None)
        sa, sj, dm = CB._pp_disease(x, ctx, s1, sa, sj, a, j, 0. * j)
        new = af.reproduction_age_structured(a, j, 0. * j, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        return ((new[0] + new[1]) / jnp.maximum(a + j, 1e-300))[lr, lc]
    G = np.stack([np.asarray(g1(float(N))) for N in NGRID]); return G.max(0), NGRID[G.argmax(0)]
""")
rep("""    viable_sink = (lp >= 1) & (Cc < 1)
    end = closed_persist(floors['1e-4'] & viable_sink, y0, y1); persists = end >= n50""",
"""    viable_sink = (lp >= 1) & (Cc < 1); viable_occ = floors['1e-4'] & (lp >= 1)
    end = closed_persist(viable_occ, y0, y1); persists = end >= n50
    Gm, Nst = gmax_closed(y1); pred_fail = Gm < 1
    conf = {'pred_fail&fails': int((viable_occ & pred_fail & ~persists).sum()), 'pred_fail&persists': int((viable_occ & pred_fail & persists).sum()),
            'pred_persist&fails': int((viable_occ & ~pred_fail & ~persists).sum()), 'pred_persist&persists': int((viable_occ & ~pred_fail & persists).sum())}
    edge = 1. / float(mf(KMIN)); band = {}
    for nm, ed in (('Kmin', edge), ('20n50', 1. / float(mf(20 * n50))), ('40n50', 1. / float(mf(40 * n50)))):
        b = (lp >= 1) & (lp < ed)
        band[nm] = dict(edge=ed, **{r: dict(land=int((b & rm).sum()), of_land=float((b & rm).sum() / rm.sum()), occupied=int((b & rm & floors['1e-4']).sum()),
                     of_occupied=float((b & rm & floors['1e-4']).sum() / max((rm & floors['1e-4']).sum(), 1)),
                     of_breeders=float(den[b & rm & floors['1e-4']].sum() / max(den[rm & floors['1e-4']].sum(), 1e-300))) for r, rm in REG.items()})
    bandK = (lp >= 1) & (lp < edge)
    conf_band = {'band&fails': int((viable_occ & bandK & ~persists).sum()), 'band&persists': int((viable_occ & bandK & persists).sum()),
                 'outside&fails': int((viable_occ & ~bandK & ~persists).sum()), 'outside&persists': int((viable_occ & ~bandK & persists).sum())}
    fails_sink = viable_occ & ~persists
    allee_rows.append(dict(era=e, n_viable_occ=int(viable_occ.sum()), n_fail=int(fails_sink.sum()), n_fail_Clt1=int((fails_sink & (Cc < 1)).sum()),
                           n_fail_Cge1=int((fails_sink & (Cc >= 1)).sum()), confusion_Gmax=conf, confusion_lp_band=conf_band, band=band,
                           fail_cells=dict(lp=lp[fails_sink].round(4).tolist(), Gmax=Gm[fails_sink].round(4).tolist(), C=Cc[fails_sink].round(3).tolist(),
                                           l1=l1[fails_sink].tolist(), end_over_n50=(end[fails_sink] / n50).round(3).tolist(),
                                           Nstar_over_n50=(Nst[fails_sink] / n50).round(2).tolist()),
                           Gmax_viable_quantiles=np.quantile(Gm[viable_occ], [0, .01, .05, .5]).round(4).tolist(),
                           end_hist=np.histogram(np.log10(np.maximum(end[viable_occ], 1e-30) / n50), bins=[-31, -6, -3, -1, 0, 1, 2, 5])[0].tolist()))
    log(e, 'confusion Gmax', conf, 'band', conf_band)""")
rep("rows, l2rows, cls_save = [], [], {}", "rows, l2rows, cls_save, allee_rows = [], [], {}, []")
rep("'persist'", "'persist; fails total (all viable)', int(fails_sink.sum())")
rep("json.dump(dict(rows=rows, level2_2010_2025=l2rows, n50=n50), open(f'{OUT}/sink_table.json'",
    "mated_tab = {f'{mm:.3f}': float(mf(mm * n50)) for mm in (1, 2, 2.9, 2.9 * np.log(2.) / gam / n50, 5, 10, KMIN / n50, 20, 40)}\n"
    "json.dump(dict(rows=rows, level2_2010_2025=l2rows, n50=n50, n50_old_wrong=np.log(2.) / gam, Kmin=KMIN, mated=mated_tab, allee=allee_rows), open(f'{OUT}/sink_table_v2.json'")
rep("f'{OUT}/sink_table_classes.npz'", "f'{OUT}/sink_table_classes_v2.npz'")
open(f'{D}/sink_table2.py', 'w').write(s)
print('written')
