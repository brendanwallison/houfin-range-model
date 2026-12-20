import sys, json
sys.argv = ['x', 'none']
exec(open(__file__.replace('tail_closedbase_v4.py', 'tail_tests_v4.py')).read())
ref = np.load(f'{OUT}/tail_ref_adults.npy')
res = {}
for nm, msk in (('true sinks closed', CLS['true sink']), ('true sinks import-only cut', None)):
    if msk is None:
        continue
    A = replay(x, closed=msk); r = summarise(A, ref, nm); res[nm] = r
    log(nm, brief(r), '+40', brief(r, 'plus40|1e-4'), 'n50 2025', brief(r, '2025|n50'), 'n50 +40', brief(r, 'plus40|n50'))
rr = summarise(ref, ref, 'ref'); log('ref n50', brief(rr, '2025|n50'), brief(rr, 'plus40|n50'))
for f in ('t1', 't2', 't5'):
    J = json.load(open(f'{OUT}/tail_{f}_v4.json')); V = J['variants'] if 'variants' in J else J['arms']
    for k, r in V.items():
        log(f, k, 'n50 2025', brief(r, '2025|n50'), 'n50 +40', brief(r, 'plus40|n50'))
json.dump(res, open(f'{OUT}/tail_closedbase_v4.json', 'w'), indent=1)
