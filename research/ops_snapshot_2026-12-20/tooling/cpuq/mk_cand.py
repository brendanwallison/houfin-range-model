"""mk_cand.py (orchestrator ~12:00): robustness of the two cutoff candidates (arm A + cutoff, arm D + cutoff; seed 1, J200):
multistarts (perturbed .3, 3 each), F5 swing necessity (c 0 / .5 / .75, CBC holdout withheld), weaker Allee n50 x.5 (+cutoff),
and arm D + cutoff + calendar term."""
import json, copy, os, glob
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'; SCR = '/scratch/07980/bwa386/houfin_cpuq/CAND'
base = json.load(open(B + '/overlays/FINAL2_J200NDF_Q.json'))
DATA_NOHOLD = open(glob.glob(Q + '/tasks*/18_F5_c050_sp_ens4.task')[0]).read().split('DATA="')[1].split('"')[0]
def last(d):
    s = sorted(glob.glob(d + '/seg*/best_params.npz'), key=lambda p: int(p.split('/seg')[1].split('/')[0])); return s[-1]
CANDS = {'mgmt': ('J200_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1', last('/scratch/07980/bwa386/houfin_cpuq/ARMX/05_ARMX_mgmt_cut')),
         'mdc': ('J200_established1951_vlFA_nativeMX_v2_mdc_specpres2_seed1', last('/scratch/07980/bwa386/houfin_cpuq/ARM/04_ARM_mdc_specpres2_seed1_cut'))}
def task(name, ind, edit, init, extra='', data=None, first=''):
    if any(os.path.exists(f'{Q}/{d}/{name}.task') for d in ('tasks', 'tasks_gpu')): return
    c = copy.deepcopy(base); c['input_dir'] = IR + ind; c['population_model']['quasi_extinction'] = {'enabled': True, 'c': 2e-4}; edit(c); c['_cpuq_note'] = name
    p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
    s = f'export CODE="{CD}"\nPROG="{PD}"\nOV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="{SCR}/{name}"\n'
    if extra: s += f'EXTRA="{extra}"\n'
    if data: s += f'DATA="{data}"\n'
    if first: s += f'FIRST="{first}"\n'
    open(f'{Q}/tasks/{name}.task', 'w').write(s); print(name)
def none(c): pass
def a050(c): c['population_model']['pinned_sites']['n50_raw'] = -4.45512
def cal(c): c['population_model']['calendar_term'] = {'enabled': True, 'knots': [1902, 1933, 1964, 1994, 2025], 'rw_sd': 0.5}
for a, (ind, init) in CANDS.items():
    task(f'05_CAND_{a}_cut_A050', ind, a050, init)
    for k, sd in [(1, 61), (2, 62), (3, 63)]:
        task(f'06_CAND_{a}_cut_pert03_{k}', ind, none, init, first=f'--perturb .3 --seed {sd}')
    for cc in ['0', '0.5', '0.75', '1']:
        task(f'07_CAND_{a}_cut_F5_c{cc.replace(".", "")}', ind, none, init, extra=('' if cc == '1' else f'--zdev_scale {cc}'), data=DATA_NOHOLD)
task('05_CAND_mdc_cut_cal', CANDS['mdc'][0], cal, CANDS['mdc'][1])
# F3 D-profile on the cutoff candidates (two-sided pin W 3e5), priority 08
for a, (ind, init) in CANDS.items():
    for D0 in ['-.45', '-.40', '-.35', '-.30', '-.25', '-.20']:
        task(f'08_CAND_{a}_cut_F3_D{D0[2:]}', ind, none, init, extra=f'--trough_pin 300000,{D0} --trough_cells {B}/inits/trough_cells_cecL1.npz')
