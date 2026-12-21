"""mk_cutkD.py: arm D + cutoff 2e-4 at J110 / J330 (inputs from kbuild_armD; init = arm D + cutoff J200 mode)."""
import json, copy, os
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
import glob
segs = sorted(glob.glob('/scratch/07980/bwa386/houfin_cpuq/ARM/04_ARM_mdc_specpres2_seed1_cut/seg*/best_params.npz'), key=lambda p: int(p.split('/seg')[1].split('/')[0]))
init = segs[-1]
for k, ovn, ind in [('J110', 'OV_K110', 'J110_established1951_vlFA_nativeMX_v2_mdc_specpres2_seed1'), ('J330', 'OV_K330', 'established1951_vlFA_nativeMX_v2_mdc_specpres2_seed1')]:
    name = f'04_CUTK_mdc_{k}'
    if not os.path.exists(IR + ind + '/metadata.pkl'): print('no input yet', k); continue
    if os.path.exists(f'{Q}/tasks/{name}.task'): continue
    c = copy.deepcopy(json.load(open(f'{B}/overlays/levers/{ovn}.json'))); c['input_dir'] = IR + ind; c['population_model']['quasi_extinction'] = {'enabled': True, 'c': 2e-4}; c['_cpuq_note'] = name
    p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
    open(f'{Q}/tasks/{name}.task', 'w').write(f'export CODE="{CD}"\nPROG="{PD}"\nOV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="/scratch/07980/bwa386/houfin_cpuq/CUTK/{name}"\n'); print(name)
