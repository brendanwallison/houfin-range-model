"""mk_more2.py (orchestrator 08:30): GPU filler of decision value.
 - arm C cutoff dose (c 1e-4, 5e-4) and cutoff + Allee x2.5 (release-dependence / native ghost outposts)
 - arm A at J110 / J330 + F10 calendar term (kernel robustness of the calendar improvement)
 - F5 swing necessity on arm A and arm C (c 0 / .5 / 1, CBC holdout withheld; scored later with score_F5.sh)
 - 2 perturbed restarts each for arm C + F10 and arm A + F10 modes when present."""
import json, copy, os
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'; SCR = '/scratch/07980/bwa386/houfin_cpuq/ARMX2'
base = json.load(open(B + '/overlays/FINAL2_J200NDF_Q.json'))
DATA_NOHOLD = open(Q + '/tasks_gpu/18_F5_c050_sp_ens4.task').read().split('DATA="')[1].split('"')[0] if os.path.exists(Q + '/tasks_gpu/18_F5_c050_sp_ens4.task') else open(Q + '/tasks/18_F5_c050_sp_ens4.task').read().split('DATA="')[1].split('"')[0]
assert '--cbc_include_holdout' not in DATA_NOHOLD
def exists(n): return any(os.path.exists(f'{Q}/{d}/{n}.task') for d in ('tasks', 'tasks_gpu'))
def task(name, ov_base, ind, edit, init, diag=True, extra='', data=None, first=''):
    if exists(name): return
    c = copy.deepcopy(ov_base); c['input_dir'] = IR + ind; edit(c); c['_cpuq_note'] = 'orchestrator 08:30 ' + name
    p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
    s = (f'export CODE="{CD}"\nPROG="{PD}"\n' if diag else '') + f'OV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="{SCR}/{name}"\n'
    if extra: s += f'EXTRA="{extra}"\n'
    if data: s += f'DATA="{data}"\n'
    if first: s += f'FIRST="{first}"\n'
    open(f'{Q}/tasks/{name}.task', 'w').write(s); print(name)
def qe(c_):
    def f(c): c['population_model']['quasi_extinction'] = {'enabled': True, 'c': c_}
    return f
def qa(c): qe(2e-4)(c); c['population_model']['pinned_sites']['n50_raw'] = -2.822444027155534
def cal(c): c['population_model']['calendar_term'] = {'enabled': True, 'knots': [1902, 1933, 1964, 1994, 2025], 'rw_sd': 0.5}
def none(c): pass
C_IN, C_INIT = 'J200_established1951_vlFA_nativeMX_v2_dcl_specpres2_seed1', B + '/inits/cpuq/armC_s1_J200.npz'
A_IN, A_INIT = 'J200_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1', B + '/inits/cpuq/armA_s1_J200.npz'
task('05_ARMX_dcl_cut1e4', base, C_IN, qe(1e-4), C_INIT)
task('05_ARMX_dcl_cut5e4', base, C_IN, qe(5e-4), C_INIT)
task('05_ARMX_dcl_cutA250', base, C_IN, qa, C_INIT)
for k, ovn, ind in [('J110', 'OV_K110', 'J110_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1'), ('J330', 'OV_K330', 'established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1')]:
    kb = json.load(open(f'{B}/overlays/levers/{ovn}.json'))
    task(f'06_ARMXk_mgmt_{k}_cal', kb, ind, cal, f'/scratch/07980/bwa386/houfin_cpuq/ARM/mgmt_s1_{k}/seg1/best_params.npz')
for a, ind, init in [('mgmt', A_IN, A_INIT), ('dcl', C_IN, C_INIT)]:
    for cc in ['0', '0.5', '1']:
        task(f'17_F5arm_{a}_c{cc.replace(".", "")}', base, ind, none, init, extra=('' if cc == '1' else f'--zdev_scale {cc}'), data=DATA_NOHOLD)
# more multistarts (basin robustness of the arm modes), priority 14
CC_INIT = '/scratch/07980/bwa386/houfin_cpuq/DCM/04_ARM_dcl_specpres2_seed1_cal'
for a, ind, init in [('mgmt', A_IN, A_INIT), ('dcl', C_IN, C_INIT)]:
    for k, sd in [(3, 43), (4, 44)]:
        task(f'14_ARMX_{a}_pert03_{k}', base, ind, none, init, diag=False, first=f'--perturb .3 --seed {sd}')
ci = [p for p in [f'{CC_INIT}/seg{i}/best_params.npz' for i in range(9, 0, -1)] if os.path.exists(p)]
if ci:
    for k, sd in [(1, 51), (2, 52)]:
        task(f'14_ARMX_dclcal_pert03_{k}', base, C_IN, cal, ci[0], first=f'--perturb .3 --seed {sd}')
