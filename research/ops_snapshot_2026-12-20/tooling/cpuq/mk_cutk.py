"""mk_cutk.py: worst-kernel check of the cutoff candidate: arm A seed 1 and v1, cutoff 2e-4, at J110 / J330 (lever kernel overlays)."""
import json, copy, os
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; IR = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
F3 = B + '/runs/final/FINAL3_J200_mode/best_params.npz'
for k, ovn, ia, iv in [('J110', 'OV_K110', 'J110_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1', 'J110_established1951_vlFA_nativeMX'),
                       ('J330', 'OV_K330', 'established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1', 'established1951_vlFA_nativeMX')]:
    kb = json.load(open(f'{B}/overlays/levers/{ovn}.json'))
    for a, ind, init in [('mgmt', ia, f'/scratch/07980/bwa386/houfin_cpuq/ARM/mgmt_s1_{k}/seg1/best_params.npz'), ('v1', iv, F3)]:
        name = f'04_CUTK_{a}_{k}'
        if os.path.exists(f'{Q}/tasks/{name}.task'): continue
        c = copy.deepcopy(kb); c['input_dir'] = IR + ind; c['population_model']['quasi_extinction'] = {'enabled': True, 'c': 2e-4}; c['_cpuq_note'] = name
        p = f'{B}/overlays/cpuq/OV_{name}.json'; json.dump(c, open(p, 'w'), indent=1)
        open(f'{Q}/tasks/{name}.task', 'w').write(f'export CODE="{CD}"\nPROG="{PD}"\nOV="{p}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="/scratch/07980/bwa386/houfin_cpuq/CUTK/{name}"\n'); print(name)
