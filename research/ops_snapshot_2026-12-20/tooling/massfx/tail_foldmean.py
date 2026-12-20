import sys, json
sys.argv = ['x', 'none']
exec(open(__file__.replace('tail_foldmean.py', 'tail_tests.py')).read())
out = {}
for k in MS:
    for mult in (.5, 1., 1.5, 2., 3., 5.):
        keep = DKM <= mult * MEAN[k] + 1e-6; nm = MS[k] * keep; nm = nm / nm.sum()
        out[f'{k}|{mult}'] = dict(fold_mean_km=float((nm * DKM).sum()), fold_mean_rel=float((nm * DKM).sum() / MEAN[k]), cut_survivor_mass=float((MS[k] * keep).sum()))
print(json.dumps({k: round(v['fold_mean_rel'], 3) for k, v in out.items()}))
json.dump(out, open(f'{OUT}/tail_foldmeans.json', 'w'), indent=1)
