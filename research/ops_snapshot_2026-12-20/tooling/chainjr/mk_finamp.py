import json, sys
def find(d):
    if isinstance(d, dict):
        if 'field_corr' in d: return d
        for v in d.values():
            r = find(v)
            if r is not None: return r
for src, amp, dst in zip(sys.argv[1::3], sys.argv[2::3], sys.argv[3::3]):
    o = json.load(open(src, encoding='utf-8')); a = json.load(open(amp, encoding='utf-8'))
    po, pa = find(o), find(a)
    assert po['field_corr']['deviation_sd_fields'] == [.2, .2, 1.0, .2], po['field_corr']['deviation_sd_fields']
    po['field_corr'] = pa['field_corr']
    json.dump(o, open(dst, 'w', encoding='utf-8'), indent=1); print('wrote', dst)
