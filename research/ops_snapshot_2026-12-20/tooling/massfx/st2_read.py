import json,numpy as np
r=json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/sink_table_v2.json'))
print(r['mated'])
for a in r['allee']:
  f=a['fail_cells']; l1=np.array(f['l1']); C=np.array(f['C']); G=np.array(f['Gmax']); lp=np.array(f['lp']); E=np.array(f['end_over_n50'])
  print(a['era'],'viable',a['n_viable_occ'],'fail',a['n_fail'],'C<1',a['n_fail_Clt1'],'C>=1',a['n_fail_Cge1'],'Gq',a['Gmax_viable_quantiles'],'endhist',a['end_hist'])
  print('  fails by L1', {int(k):int((l1==k).sum()) for k in np.unique(l1)}, 'lp q', np.quantile(lp,[0,.5,1]).round(3), 'G q', np.quantile(G,[0,.5,1]).round(3), 'end q', np.quantile(E,[0,.5,1]).round(4))
  print('  band', {k:(round(v['edge'],5), v['All']) for k,v in a['band'].items()})
