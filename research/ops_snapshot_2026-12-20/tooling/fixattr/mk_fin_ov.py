import json, copy
def flat(d, p=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out.update(flat(v, p + (k,)))
        else: out[p + (k,)] = v
    return out
def setp(d, p, v):
    for k in p[:-1]: d = d.setdefault(k, {})
    d[p[-1]] = v
L = lambda f: json.load(open(f, encoding='utf-8'))
base, lt = flat(L('OV_KA_mv_FP_newprior_local.json')), flat(L('OV_KA_mv_FP_newprior_local_logtab.json'))
dlt = {k: v for k, v in lt.items() if base.get(k, '__missing') != v}
assert not [k for k in base if k not in lt], 'logtab removes keys'
print('logtab diffs:', dlt)
for src, dst in [('OV_KA_mv_FP_newprior_both_local.json', 'OV_KA_mv_FP_newprior_fin_local.json'),
                 ('OV_KA_mv_HO_FP_newprior_both_local.json', 'OV_KA_mv_HO_FP_newprior_fin_local.json')]:
    o = L(src); fo = flat(o)
    for k, v in dlt.items():
        assert fo.get(k) == base.get(k), (src, k, fo.get(k), base.get(k))
        setp(o, k, v)
    json.dump(o, open(dst, 'w', encoding='utf-8'), indent=1); print('wrote', dst)
b2 = flat(L('OV_KA_mv_FP_newprior_both_local.json'))
print('both vs base:', {k: (base.get(k), v) for k, v in b2.items() if base.get(k, '__m') != v})
