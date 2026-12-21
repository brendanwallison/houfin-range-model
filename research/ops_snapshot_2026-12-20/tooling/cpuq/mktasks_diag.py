"""mktasks_diag.py GROUP [--dry] : task files for the code_diag round (08_cut, 09_pc, 18_F5, 25_F3), all J200, all on the
diagnostic code copy $B/code_diag (laplace_fit_diag.py). Overlays: the orchestrator's $B/overlays/cpuq/OV_<desk>.json
(FINAL2_J200NDF_Q with input_dir swapped) + one edit per group, written to $B/overlays/cpuq/OV_<group>_<desk>.json.
(code_diag subagent 2026-11-11; mktasks.py itself untouched.)"""
import json, sys, os, copy
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'; Q = B + '/runs/cpuq'; I = B + '/inits'
IS = '/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/J200_established1951_vlFA_nativeMX'
SCR = '/scratch/07980/bwa386/houfin_cpuq'
CODE = B + '/code_diag'; PROG = CODE + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
F3 = B + '/runs/final/FINAL3_J200_mode/best_params.npz'
DESK = {'v1': ('', F3), 'sp_ens4': ('_v2_nomgmt_specpres2_ens4', I + '/cpuq/sp_ens4.npz'),
        'sp_seed3': ('_v2_nomgmt_specpres2_seed3', I + '/cpuq/sp_seed3.npz'),
        'nm_seed2': ('_v2_nomgmt_seed2', I + '/cpuq/nm_seed2.npz')}
# FINAL3 data flags = lane.sh DATA0; F5 drops --cbc_include_holdout (CBC holdout circles withheld for scoring)
DATA0 = (f"--range_absence {B}/inits/range_absence_final.npz --specimens {B}/inits/specimens_cache_collectors.npz --specimen_counts "
         f"--native_viable {B}/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts "
         f"/work/07980/bwa386/ls6/houfin/research/grid54/inputs/cbc_early_20261110_rel1000/cbc_early.npz --cbc_count_mode latent "
         f"--cbc_source bbl --cbc_bbl_pairs {B}/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl {B}/inits/bbl_adult_marray.npz "
         f"--bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros")
DATA_HO = DATA0.replace(' --cbc_include_holdout', '')
assert DATA_HO != DATA0
TCELLS = B + '/inits/trough_cells_cecL1.npz'
DRY = '--dry' in sys.argv


def base_ov(d):
    p = f'{B}/overlays/cpuq/OV_{d}.json'; c = json.load(open(p))
    assert c['input_dir'] == IS + DESK[d][0], (p, c['input_dir'])
    return p, c


def ov(group, d, note, edit):
    _, c = base_ov(d); c = copy.deepcopy(c); edit(c)
    c['_cpuq_note'] = c.get('_cpuq_note', '') + f' | code_diag {group}: {note}'
    p = f'{B}/overlays/cpuq/OV_{group}_{d}.json'
    if not DRY:
        json.dump(c, open(p, 'w'), indent=1)
    return p


def task(name, **kw):
    p = f'{Q}/tasks/{name}.task'
    assert not os.path.exists(p), p
    body = f'export CODE="{CODE}"\nPROG="{PROG}"\n' + ''.join(f'{k}="{v}"\n' for k, v in kw.items())
    if DRY:
        print('---', p); print(body)
    else:
        open(p, 'w').write(body); print(p)


g = sys.argv[1]
if g == 'cut':      # population_model.quasi_extinction c = 2e-4 (~20 birds per 54-km cell), from each fit's end point
    def ed(c):
        assert 'quasi_extinction' not in c['population_model']
        c['population_model']['quasi_extinction'] = {'enabled': True, 'c': 2e-4}
    for d in ['v1', 'sp_ens4', 'sp_seed3']:
        o = ov('cut', d, 'population_model.quasi_extinction {enabled, c 2e-4}', ed)
        task(f'08_cut_{d}', OV=o, INIT=DESK[d][1], MAXIT=2500, RUNDIR=f'{SCR}/cut/{d}')
if g == 'cal':      # F10: one shared continental calendar multiplier on Fmax, exp(g(t)), g(2025) = 0, RW(.5) on knot increments
    def ed(c):
        assert 'calendar_term' not in c['population_model']
        c['population_model']['calendar_term'] = {'enabled': True, 'knots': [1902, 1933, 1964, 1994, 2025], 'rw_sd': 0.5}
    for d in ['sp_ens4', 'v1', 'sp_seed3']:
        o = ov('cal', d, 'population_model.calendar_term {knots 1902/1933/1964/1994/2025, rw_sd .5}', ed)
        task(f'07_cal_{d}', OV=o, INIT=DESK[d][1], MAXIT=2500, RUNDIR=f'{SCR}/cal/{d}')
if g == 'pc':       # path compounding under readout.split (diagnostic), segmented features in <input>_seg4
    def ed(c):
        assert 'path_compounding' not in c['population_model']
        c['input_dir'] = c['input_dir'] + '_seg4'
        c['population_model']['path_compounding'] = {'enabled': True, 'n_seg': 4, 'reference': 'endpoint', 'lambda_scale': .25,
                                                     'length_km': 100.0, 'cell_km': 54.0, 'terms': 'coupled'}
    for d in ['v1', 'sp_ens4']:
        o = ov('pc', d, 'path_compounding {n_seg 4, endpoint, HalfNormal(.25), coupled}; input_dir + _seg4', ed)
        # --arrays_as_args: data arrays as jit arguments (the 6.6 GB segment cube is otherwise embedded as a compile constant)
        task(f'09_pc_{d}', OV=o, INIT=DESK[d][1], MAXIT=2500, RUNDIR=f'{SCR}/pc/{d}', EXTRA='--arrays_as_args')
if g == 'F5':       # swing amplitude c; CBC holdout circles WITHHELD (DATA_HO) so they can be scored afterwards
    for d in ['v1', 'sp_ens4', 'nm_seed2']:
        o, _ = base_ov(d)
        for cv in [0., .25, .5, .75, 1.]:
            ex = '' if cv == 1. else f'--zdev_scale {cv:g}'      # c = 1: no flag (the unmodified model, holdout withheld)
            task(f'18_F5_c{int(round(cv * 100)):03d}_{d}', OV=o, INIT=DESK[d][1], MAXIT=2500, RUNDIR=f'{SCR}/F5/c{int(round(cv * 100)):03d}_{d}',
                 DATA=DATA_HO, EXTRA=ex)
if g == 'F3':       # two-sided pin of the --trough statistic D (1902-50 GP minus ETF mean potential lambda)
    W = float(os.environ.get('PIN_W', '3e5'))
    for d in ['v1', 'sp_ens4', 'sp_seed3']:
        o, _ = base_ov(d)
        for d0 in [-.45, -.40, -.35, -.30, -.25, -.20, -.15, -.10]:
            task(f'25_F3_D{int(round(-d0 * 100)):03d}_{d}', OV=o, INIT=DESK[d][1], MAXIT=2500, RUNDIR=f'{SCR}/F3/D{int(round(-d0 * 100)):03d}_{d}',
                 EXTRA=f'--trough_pin {W:g},{d0:g} --trough_cells {TCELLS}')
