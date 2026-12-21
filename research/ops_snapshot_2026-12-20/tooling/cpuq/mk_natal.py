"""mk_natal.py (orchestrator ~16:00, user-approved): arm A seed 1 + cutoff 2e-4 with the BBL natal movement likelihood
(--natal natal_records.npz --natal_form cell --natal_t_offset 1) at J110 / J200 / J330, each from that kernel's arm A + cutoff mode;
plus gamma fixed at 0 (code_diag --natal_gamma_fixed 0) as a sensitivity. natal_records.npz on TACC = the OLDER 310-juvenile version."""
import json, glob, os
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; CD = B + '/code_diag'; PD = CD + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
def last(d):
    s = sorted(glob.glob(d + '/seg*/best_params.npz'), key=lambda p: int(p.split('/seg')[1].split('/')[0])); return s[-1]
K = {'J200': (B + '/overlays/cpuq/OV_05_ARMX_mgmt_cut.json', last('/scratch/07980/bwa386/houfin_cpuq/ARMX/05_ARMX_mgmt_cut')),
     'J110': (B + '/overlays/cpuq/OV_04_CUTK_mgmt_J110.json', last('/scratch/07980/bwa386/houfin_cpuq/CUTK/04_CUTK_mgmt_J110')),
     'J330': (B + '/overlays/cpuq/OV_04_CUTK_mgmt_J330.json', last('/scratch/07980/bwa386/houfin_cpuq/CUTK/04_CUTK_mgmt_J330'))}
NAT = f'--natal {B}/inits/natal_records.npz --natal_form cell --natal_t_offset 1'
for k, (ov, init) in K.items():
    assert os.path.exists(ov), ov
    for tag, extra in [('', NAT), ('_g0', NAT + ' --natal_gamma_fixed 0')]:
        n = f'03_NAT_mgmt_cut_{k}{tag}'
        if os.path.exists(f'{Q}/tasks/{n}.task'): continue
        open(f'{Q}/tasks/{n}.task', 'w').write(f'export CODE="{CD}"\nPROG="{PD}"\nOV="{ov}"\nINIT="{init}"\nMAXIT="2500"\nRUNDIR="/scratch/07980/bwa386/houfin_cpuq/NAT/{n}"\nEXTRA="{extra}"\n'); print(n, init)
