import numpy as np
a=np.load('E:/Datasets/houfin/grid54/sandbox/SCREEN/offset_margin_fin.npz'); b=np.load('E:/Datasets/houfin/grid54/sandbox/SCREEN/offset_margin_finkx.npz')
Z={**{k:a[k] for k in a.files},**{k:b[k] for k in b.files}}
reg={'Great Plains':[9],'East':[8],'West':[6,7,10,11,12,13]}
for rn,c in reg.items():
    s=np.isin(Z['eco'],c)&(Z['n']>=3); y=Z['y'][s]
    yb=np.digitize(y,[0.2,1,3,10,30])
    print(f'\n### {rn} (routes with >=3 years, n={s.sum()}): by observed route mean count')
    print('| observed bin | routes | observed mean | FIN process | FINKX process | FIN offset | FINKX offset | FIN |log(obs/proc)| | FINKX |')
    print('|---|---|---|---|---|---|---|---|---|')
    for k,l in enumerate(['<0.2','0.2-1','1-3','3-10','10-30','>30']):
        w=yb==k
        if not w.any(): continue
        f=Z['FIN_mu0'][s][w]; x=Z['FINKX_mu0'][s][w]
        ef=np.mean(np.abs(np.log((y[w]+.1)/(f+.1)))); ex=np.mean(np.abs(np.log((y[w]+.1)/(x+.1))))
        print(f'| {l} | {w.sum()} | {y[w].mean():.2f} | {f.mean():.2f} | {x.mean():.2f} | {Z["FIN_off"][s][w].mean():+.2f} | {Z["FINKX_off"][s][w].mean():+.2f} | {ef:.2f} | {ex:.2f} |')
