"""mk_armD2.py: plain arm D (management kept but de-clocked + specimens) got two concurrent GPU runs (09:22-09:38) and a stiff surface
(gradients 1e4-5e5); restart cleanly from its best point (seg2, 207,099.0) without and with the quasi-extinction cutoff 2e-4."""
import json, copy, os
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
INIT = '/scratch/07980/bwa386/houfin_cpuq/ARM/mdc_specpres2_seed1/seg2/best_params.npz'; ind = IR + 'J200_established1951_vlFA_nativeMX_v2_mdc_specpres2_seed1'
base = json.load(open(B + '/overlays/FINAL2_J200NDF_Q.json'))
for name, cut in [('04_ARM_mdc_specpres2_seed1_r2', False), ('04_ARM_mdc_specpres2_seed1_cut', True)]:
    c = copy.deepcopy(base); c['input_dir'] = ind; c['_cpuq_note'] = name
    if cut: c['population_model']['quasi_extinction'] = {'enabled': True, 'c': 2e-4}
    p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
    s = (f'export CODE="{CD}"\nPROG="{PD}"\n' if cut else '') + f'OV="{p}"\nINIT="{INIT}"\nMAXIT="2500"\nRUNDIR="/scratch/07980/bwa386/houfin_cpuq/ARM/{name}"\n'
    open(f'{Q}/tasks/{name}.task', 'w').write(s); print(name)
