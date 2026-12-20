import sys
s = open(sys.argv[1]).read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
# closed-cell variant: in target cells nothing moves (all adults stay, all juveniles stay as stayers)
R("def replay(tmask, ext=EXT):\n    Tg = zero.at[lr, lc].set(jnp.asarray(tmask, jnp.float64)); keep = 1. - Tg\n",
  "def replay(tmask, ext=EXT, closed=False):\n    Tg = zero.at[lr, lc].set(jnp.asarray(tmask, jnp.float64)); keep = 1. - Tg\n")
R("        ap, js, ja = move(a, j)\n        ap = keep * ap + Tg * (a * diag[0]); ja = keep * ja + Tg * (j * diag[2])     # import cut in target cells (no-op if none)\n",
  "        if closed:   # target cells closed: their birds neither leave nor are joined by immigrants (others move as fitted)\n"
  "            ap, js, ja = move(a * keep, j * keep)\n"
  "            ap = keep * ap + Tg * a; js = keep * js + Tg * j; ja = keep * ja\n"
  "        else:\n"
  "            ap, js, ja = move(a, j)\n"
  "            ap = keep * ap + Tg * (a * diag[0]); ja = keep * ja + Tg * (j * diag[2])     # import cut in target cells (no-op if none)\n")
# replace the main sections: only the viable-sink closed run + per-cell outputs
i = s.index("res = dict(start=START")
s = s[:i] + '''mk = SETS['viable_sink']
ref = replay(np.zeros_like(occ)); cutE = replay(mk); cutC = replay(mk, closed=True)
lamT = np.asarray(R['lam'])                                                   # (T, NL) potential growth by year
i25 = 2025 - START
mated = lambda N: 1. - np.exp(-gam * np.maximum(N, 0.))
np.savez_compressed(f'{OUT}/pseudo_sink_closed.npz', ref=ref.astype(np.float32), cut_export=cutE.astype(np.float32), cut_closed=cutC.astype(np.float32),
                    target=mk, lam2025=lamT[-1], lam_era=lp, den=m[f'den_{e}'], l1=l1, gamma=gam)
log('PS2DONE', 'ref vs fitted', float(np.abs(ref[:T - start] - np.asarray(states[1])[start:, np.asarray(lr), np.asarray(lc)]).max()))
'''
open(sys.argv[2], 'w').write(s); print('ok')
