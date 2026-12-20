import numpy as np
O='E:/Datasets/houfin/grid54/sandbox/SCREEN/natgrp_fin/rec/'
m=np.load('E:/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/meta.npz',allow_pickle=True); l1,lat=m['l1'],m['lat']
nm={9:'Great Plains',8:'Eastern Temperate Forests'}
for age in ('juv','adult'):
    a=np.load(O+f'rec_KA_FP_F_{age}.npz'); b=np.load(O+f'rec_KAJR5_final_{age}.npz')
    assert (a['c']==b['c']).all()
    c=a['c']; obs=(a['d']!=c).astype(float); L=l1[c]; la=lat[c]
    W=~np.isin(L,[8,9])
    sets=[('all',np.ones(len(c),bool)),('Great Plains',L==9),('  central belt 36-44N',(L==9)&(la>=36)&(la<44)),('  rest of Great Plains',(L==9)&~((la>=36)&(la<44))),('Eastern Temperate Forests',L==8),('West and north',W)]
    print(f'\n### {"Juvenile" if age=="juv" else "Adult"} records\n| records | n | observed moved | predicted, current | predicted, corrected | log-lik, current | log-lik, corrected |\n|---|---|---|---|---|---|---|')
    for lab,k in sets:
        if k.sum()==0: continue
        print(f'| {lab} | {k.sum()} | {obs[k].mean():.2f} | {1-a["own"][k].mean():.2f} | {1-b["own"][k].mean():.2f} | {a["llr"][k].sum():.1f} | {b["llr"][k].sum():.1f} |')
