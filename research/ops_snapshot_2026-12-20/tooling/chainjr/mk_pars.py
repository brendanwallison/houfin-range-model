"""12-16 parsimony arms (user): SPL0 readout.split false; AMP5 field deviation sd .5 all four; AMP5C = AMP5 + capacity's correlation targets = the others'.
usage: mk_pars.py SRC.json OUTPREFIX   -> OUTPREFIX_{spl0,amp5,amp5c}.json"""
import json, sys, copy
src, pre = sys.argv[1:3]; d0 = json.load(open(src, encoding='utf-8'))
pm0 = d0['population_model']; fc0 = pm0['manifold_prior']['field_corr']
assert pm0['readout']['split'] is True and fc0['deviation_sd_fields'] == [0.2, 0.2, 1.0, 0.2]
assert fc0['pairwise']['default_target'] == 0.95 and fc0['pairwise']['h_floor']['default_target'] == 0.98
assert fc0['pairwise']['targets'] == {'sa-k': 0.895, 'r-k': 0.895, 'k-sj': 0.895} and fc0['pairwise']['h_floor']['targets'] == {'k': 0.915}
def out(tag, f, note):
    d = copy.deepcopy(d0); f(d['population_model']); d['population_model'][f'_pars_{tag}_comment'] = note
    p = f'{pre}_{tag}.json'; json.dump(d, open(p, 'w', encoding='utf-8'), indent=1); print('wrote', p)
def spl0(pm): pm['readout']['split'] = False
def amp5(pm): pm['manifold_prior']['field_corr']['deviation_sd_fields'] = [0.5, 0.5, 0.5, 0.5]
def amp5c(pm):
    amp5(pm); pw = pm['manifold_prior']['field_corr']['pairwise']; pw['targets'] = {}; pw['h_floor']['targets'] = {}
out('spl0', spl0, '12-16 user parsimony arm: readout.split false (each field reads its own weights on Z(t) every year; no 1996-2025 level/within split)')
out('amp5', amp5, '12-16 user parsimony arm: field_corr.deviation_sd_fields [.5,.5,.5,.5] (was [.2,.2,1,.2]: capacity no longer special in amplitude)')
out('amp5c', amp5c, '12-16 parsimony arm: AMP5 + capacity correlation targets equal to the others (pairwise .95, floor vs H .98; were .895 / .915)')
