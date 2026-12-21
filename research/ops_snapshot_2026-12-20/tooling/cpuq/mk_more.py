"""mk_more.py: brakes / calendar / multistart on the arm A and arm C seed-1 modes (orchestrator 07:20)."""
import json, copy, os
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'; SCR = '/scratch/07980/bwa386/houfin_cpuq/ARMX'
base = json.load(open(B + '/overlays/FINAL2_J200NDF_Q.json'))
ARMS = {'mgmt': ('J200_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1', B + '/inits/cpuq/armA_s1_J200.npz'),
        'dcl': ('J200_established1951_vlFA_nativeMX_v2_dcl_specpres2_seed1', B + '/inits/cpuq/armC_s1_J200.npz')}
def task(name, edit, init, diag, first=''):
    if os.path.exists(f'{Q}/tasks/{name}.task') or os.path.exists(f'{Q}/tasks_gpu/{name}.task'): return
    c = copy.deepcopy(base); c['input_dir'] = IR + ind; edit(c); c['_cpuq_note'] = 'orchestrator 07:20 ' + name
    p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
    s = (f'export CODE="{CD}"\nPROG="{PD}"\n' if diag else '') + f'OV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="{SCR}/{name}"\n' + (f'FIRST="{first}"\n' if first else '')
    open(f'{Q}/tasks/{name}.task', 'w').write(s); print(name)
def cut(c): c['population_model']['quasi_extinction'] = {'enabled': True, 'c': 2e-4}
def a250(c): c['population_model']['pinned_sites']['n50_raw'] = -2.822444027155534
def cal(c): c['population_model']['calendar_term'] = {'enabled': True, 'knots': [1902, 1933, 1964, 1994, 2025], 'rw_sd': 0.5}
def none(c): pass
for a, (ind, init) in ARMS.items():
    task(f'05_ARMX_{a}_cut', cut, init, True)
    task(f'05_ARMX_{a}_A250', a250, init, False)
    if a == 'mgmt': task(f'05_ARMX_{a}_cal', cal, init, True)
    for k, sd in enumerate([41, 42]):
        task(f'14_ARMX_{a}_pert03_{k + 1}', none, init, False, first=f'--perturb .3 --seed {sd}')
# F3 profiles (two-sided D pin, W 3e5, as 25_F3_*) on the arm A / arm C seed-1 modes, priority 16
for a, (ind, init) in ARMS.items():
    c = copy.deepcopy(base); c['input_dir'] = IR + ind; c['_cpuq_note'] = 'F3 profile base ' + a
    p = f'{B}/overlays/cpuq/OV_F3arm_{a}.json'; json.dump(c, open(p, 'w'), indent=1)
    for D0 in ['-.45', '-.40', '-.35', '-.30', '-.25', '-.20', '-.15', '-.10']:
        name = f'16_F3arm_{a}_D{D0[2:]}'
        if os.path.exists(f'{Q}/tasks/{name}.task'): continue
        open(f'{Q}/tasks/{name}.task', 'w').write(f'export CODE="{CD}"\nPROG="{PD}"\nOV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="{SCR}/{name}"\nEXTRA="--trough_pin 3e5,{D0}"\n'); print(name)
