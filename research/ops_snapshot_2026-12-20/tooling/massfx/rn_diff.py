import json
D = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/'
a = json.load(open(D + 'NUMBERS_MAP_oldfirstocc.json')); b = json.load(open(D + 'NUMBERS_MAP_newfirstocc.json'))
A = {r['key']: r for r in a['rows']}; B = {r['key']: r for r in b['rows']}
n = 0
for k, rb in B.items():
    ra = A.get(k, {})
    if ra.get('value') != rb.get('value'):
        n += 1; print(f"{k} (line {rb.get('line')}): {ra.get('value')} -> {rb.get('value')} | draft '{rb.get('draft')}' | {rb.get('note', '')[:110]}")
print('changed', n, 'of', len(B))
