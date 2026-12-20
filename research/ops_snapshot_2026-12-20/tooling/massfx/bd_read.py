import json
r = json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/band_diag.json'))
for e, E in r['eras'].items():
    print(e, {k: (v['n'], v['K_near_floor'], v['K_med_over_Kmin'] and round(v['K_med_over_Kmin'], 1), v['den_med_over_n50'] and round(v['den_med_over_n50'], 1)) for k, v in E['floor'].items()})
    for rg in ('Great Plains', 'Eastern Temperate Forests', 'West'):
        print('   ', rg, 'occ .02', {k: round(v, 1) for k, v in E['excess'][rg]['occ_0.02'].items()}, 'occ .10', {k: round(v, 1) for k, v in E['excess'][rg]['occ_0.1'].items()}, 'land .10', {k: round(v, 1) for k, v in E['excess'][rg]['land_0.1'].items()})
        print('    bbs', {k: (v['cells'], v['cells_with_bbs_pos'], round(v['pos_records_per_100_cells'])) for k, v in E['bbs'][rg].items()})
