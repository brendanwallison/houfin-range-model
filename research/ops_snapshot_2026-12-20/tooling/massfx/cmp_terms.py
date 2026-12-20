import json, sys
F = '/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/'
a, b = sys.argv[1], sys.argv[2]
ra, rb = json.load(open(F + a + '/result.json')), json.load(open(F + b + '/result.json'))
def flat(r):
    for k in ('final_terms', 'terms', 'components', 'final'):
        if isinstance(r.get(k), dict): return r[k], k
    return {k: v for k, v in r.items() if isinstance(v, (int, float))}, 'top'
ta, ka = flat(ra); tb, kb = flat(rb)
print('keys', ka, kb, [k for k in ra.keys()][:30])
rows = sorted(((k, ta[k] - tb[k]) for k in ta if k in tb and isinstance(ta[k], (int, float)) and isinstance(tb[k], (int, float))), key=lambda z: -abs(z[1]))
for k, d in rows[:30]:
    print(f'{k:28s} {a} {ta[k]:14.3f}  {b} {tb[k]:14.3f}  diff {d:+10.3f}')
print('only in', a, [k for k in ta if k not in tb])
