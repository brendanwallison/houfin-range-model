import json,numpy as np
r=json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/sink_table_v3.json'))
K=['habitat sink','pseudo-sink','mate-limited true sink','source']
for fl in ('1e-4','n50'):
  print('== floor',fl,' cells land/occ/breeders')
  for row in r['rows']:
    if row['floor']!=fl: continue
    print(f"{row['era']} {row['region'][:5]:5s} occ {row['occupied_cells']:4d}/{row['land_cells']:4d} | "+' | '.join(f"{k.split()[0][:6]} {row[k]['cells']:4d} {row[k]['of_land']:.3f}/{row[k]['of_occupied']:.3f}/{row[k]['of_breeders']:.3f}" for k in K))
for a in r['allee']:
  f=a['fail_cells']; print(a['era'],'fail',a['n_fail'],'C<1',a['n_fail_Clt1'],'lp med',np.median(f['lp']).round(3),'Gmax med',np.median(f['Gmax']).round(3),'Nstar/n50 med',np.median(f['Nstar_over_n50']), 'L1',{int(k):int((np.array(f['l1'])==k).sum()) for k in np.unique(f['l1'])})
  print('  band',{k:(round(v['edge'],4),{rr:(v[rr]['land'],v[rr]['occupied'],round(v[rr]['of_breeders'],5)) for rr in ('Great Plains','Eastern Temperate Forests','West','All')}) for k,v in a['band'].items()})
