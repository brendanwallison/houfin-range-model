"""mktasks.py GROUP : write overlays (base overlays/FINAL2_J200NDF_Q.json, input_dir swapped / readout edits) and task files."""
import json, sys, os, copy, glob
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; I = B + '/inits'
IS = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/J200_established1951_vlFA_nativeMX'
SCR = '/scratch/07980/bwa386/houfin_cpuq'
base = json.load(open(B + '/overlays/FINAL2_J200NDF_Q.json'))
assert base['input_dir'] == IS
os.makedirs(B + '/overlays/cpuq', exist_ok=True); os.makedirs(Q + '/tasks', exist_ok=True)
F3 = B + '/runs/final/FINAL3_J200_mode/best_params.npz'
DESK = {'v1': ('', F3), 'v2s1': ('_v2', I + '/cpuq/v2s1.npz'), 'v2s2': ('_v2_seed2', I + '/cpuq/v2s2.npz')}
for t in ['ens4', 'ens4gpa', 'seed1', 'seed2', 'seed3', 'seed4']:
    DESK['nm_' + t] = ('_v2_nomgmt_' + t, I + f'/cpuq/nm_{t}.npz')
for t in ['ens4', 'seed1', 'seed2', 'seed3', 'seed4']:
    DESK['sp_' + t] = ('_v2_nomgmt_specpres2_' + t, I + f'/cpuq/sp_{t}.npz')
def ov(tag, suffix, edit=None):
    c = copy.deepcopy(base); c['input_dir'] = IS + suffix
    c['_cpuq_note'] = f'orchestrator 2026-11-11: FINAL2_J200NDF_Q with input_dir {IS + suffix}' + (f'; {edit[0]}' if edit else '')
    if edit: edit[1](c)
    p = f'{B}/overlays/cpuq/OV_{tag}.json'; json.dump(c, open(p, 'w'), indent=1); return p
def task(name, **kw):
    p = f'{Q}/tasks/{name}.task'
    open(p, 'w').write(''.join(f'{k}="{v}"\n' for k, v in kw.items())); print(p)
g = sys.argv[1]
if g == 'levers':
    for i, lab in enumerate('A050 A200 A250 F050 F200 NUfree NU08 NU21 FL2 DLm2 DLp2'.split()):
        task(f'10_L_{lab}', OV=f'{B}/overlays/levers/OV_{lab}.json', INIT=F3, MAXIT=2500, RUNDIR=f'{B}/runs/levers/{lab}')
if g == 'F1':
    for d, (suf, init) in DESK.items():
        if not os.path.exists(init): print('skip (no init yet)', d); continue
        o = ov(d, suf)
        if not (d.startswith('v') or d == 'nm_seed4'):     # 700-capped fits: continue to 2,500 total
            task(f'20_F1c_{d}', OV=o, INIT=init, MAXIT=1800, RUNDIR=f'{SCR}/F1/cont_{d}')
        task(f'21_F1p_{d}', OV=o, INIT=init, MAXIT=2500, RUNDIR=f'{SCR}/F1/pert03_{d}', FIRST=f'--perturb .3 --seed {31 + list(DESK).index(d)}')
if g == 'F8':
    def ed(c): r = c['population_model']['readout']; assert r['within_shared'] == 'demographic'; r['within_shared'] = None; r['within_corr'] = {'a': 8.0, 'b': 2.0}
    for d in ['v1', 'sp_ens4', 'sp_seed3']:
        suf, init = DESK[d]
        o = ov('F8_' + d, suf, ('F8: readout.within_shared null + within_corr Beta(8,2)', ed))
        task(f'15_F8_{d}', OV=o, INIT=init, MAXIT=2500, RUNDIR=f'{SCR}/F8/{d}')
if g == 'F2a':   # non-habitat brake on the new DESK: stronger Allee (lever overlays with input_dir swapped), J200
    for lab in ['A200', 'A250']:
        lv = json.load(open(f'{B}/overlays/levers/OV_{lab}.json'))
        for d in ['sp_ens4', 'sp_seed3', 'sp_seed2']:
            suf, init = DESK[d]
            c = copy.deepcopy(lv); assert c['input_dir'] == IS; c['input_dir'] = IS + suf
            c['_cpuq_note'] = f'F2a: lever {lab} overlay with input_dir {IS + suf}'
            p = f'{B}/overlays/cpuq/OV_F2a_{lab}_{d}.json'; json.dump(c, open(p, 'w'), indent=1)
            task(f'12_F2a_{lab}_{d}', OV=p, INIT=init, MAXIT=2500, RUNDIR=f'{SCR}/F2a/{lab}_{d}')
if g == 'F2':    # factorial DESK x kernel x n50 x cutoff on code_diag (flag-off identical); J200 pin/no-cutoff and x2.5/no-cutoff cells exist elsewhere
    CD = B + '/code_diag'; PROGD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
    KOV = {'J200': B + '/overlays/FINAL2_J200NDF_Q.json', 'J110': B + '/overlays/levers/OV_K110.json', 'J330': B + '/overlays/levers/OV_K330.json'}
    KIN = {'J200': 'J200_established1951_vlFA_nativeMX', 'J110': 'J110_established1951_vlFA_nativeMX', 'J330': 'established1951_vlFA_nativeMX'}
    IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
    for d, dsuf in [('v1', ''), ('sp_ens4', '_v2_nomgmt_specpres2_ens4'), ('sp_seed3', '_v2_nomgmt_specpres2_seed3')]:
        init = DESK[d][1]
        for k in ['J200', 'J110', 'J330']:
            ind = IR + KIN[k] + dsuf
            if not os.path.exists(ind + '/metadata.pkl'): print('skip (no input yet)', d, k); continue
            for a in ['pin', 'x250']:
                for cut in ['0', '1e-4']:
                    if k == 'J200' and cut == '0': continue
                    name = f'13_F2_{d}_{k}_{a}_c{cut}'
                    if os.path.exists(f'{Q}/tasks/{name}.task') or glob.glob(f'{Q}/tasks_aborted/{name}.task*'): continue
                    c = copy.deepcopy(json.load(open(KOV[k]))); c['input_dir'] = ind
                    if a == 'x250': c['population_model']['pinned_sites']['n50_raw'] = -2.822444027155534
                    if cut != '0': c['population_model']['quasi_extinction'] = {'enabled': True, 'c': float(cut)}
                    c['_cpuq_note'] = f'F2: {d} {k} n50 {a} cutoff {cut}'
                    p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
                    open(f'{Q}/tasks/{name}.task', 'w').write(f'export CODE="{CD}"\nPROG="{PROGD}"\nOV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="{SCR}/F2/{name}"\n')
                    print(name)
