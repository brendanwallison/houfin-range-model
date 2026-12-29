import numpy as np, json, sys
a, b = sys.argv[1], sys.argv[2]
za, zb = np.load(a + '/smc_state.npz'), np.load(b + '/smc_state.npz')
ka, kb = set(za.files), set(zb.files)
print('keys only in', a.split('/')[-1], sorted(ka - kb), '| only in', b.split('/')[-1], sorted(kb - ka))
for k in sorted(ka & kb):
    x, y = za[k], zb[k]
    eq = np.array_equal(x, y)
    try: d = float(np.max(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0
    except Exception: d = None
    print(f'  {k:8s} identical={eq} maxabs={d}')
def rows(p):
    return [json.loads(l) for l in open(p + '/run.log') if l.startswith('{"stage": "smc_stage"')]
ra, rb = rows(a), rows(b)
skip = {'sec', 'hours', 'sec_moves', 'speed'}
for i, (x, y) in enumerate(zip(ra, rb)):
    diff = {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if k not in skip and x.get(k) != y.get(k)}
    print(f'  smc_stage row {i+1}: {"identical (timing fields excluded)" if not diff else diff}')
print('  stage rows', len(ra), len(rb))
