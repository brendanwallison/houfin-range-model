import json, sys
src, dst = sys.argv[1], sys.argv[2]
o = json.load(open(src)); lk = o['population_model']['learned_kernel']
assert lk['shape_prior']['ad']['kappa'] == 20.0 and lk['shape_prior']['juv']['kappa'] == 12.0 and lk['mean_prior']['juv']['kappa'] == 8.0 and lk['mean_prior']['ad']['kappa'] == 8.0
lk['shape_prior']['ad']['kappa'] = 12.0; lk['shape_prior']['juv']['kappa'] = 8.0; lk['mean_prior']['juv']['kappa'] = 5.0; lk['mean_prior']['ad']['kappa'] = 5.0
lk['_mv_comment'] = ('12-09 (user: priors mostly for tractability; less informed is better; concern the model clamps movement): kernel shape '
                     'priors ad kappa 20 -> 12 (Beta(10,10) -> Beta(6,6)), juv 12 -> 8 (Beta(6,6) -> Beta(4,4)); mean-distance kappa 8 -> 5 both ages, '
                     'same modes and bounds; leaving priors as lv10 (in the source overlay)')
nl = o['population_model']['native_leave']; assert nl['juv'] == [10.0, 1.65], nl['juv']
json.dump(o, open(dst, 'w'), indent=1); print('wrote', dst)
