import numpy as np, sys
Z=np.load(sys.argv[1]); A=sys.argv[2].split(','); ref=A[0]
reg={'Great Plains':[9],'East':[8],'West':[6,7,10,11,12,13]}
for rn,codes in reg.items():
    s=np.isin(Z['eco'],codes)&(Z['n']>=3)
    q=np.quantile(Z[ref+'_mu0'][s],[.2,.4,.6,.8]); b=np.digitize(Z[ref+'_mu0'][s],q)
    print(f'\n### {rn}: routes by {ref} process mean (quintiles), n={s.sum()}')
    print('| bin | routes | observed | '+' | '.join(f'{a} process / offset' for a in A)+' |'); print('|---|---|---|'+'---|'*len(A))
    for k in range(5):
        w=b==k; print(f'| {k+1} | {w.sum()} | {Z["y"][s][w].mean():.2f} | '+' | '.join(f'{Z[a+"_mu0"][s][w].mean():.2f} / {Z[a+"_off"][s][w].mean():+.2f}' for a in A)+' |')
    yb=np.digitize(Z['y'][s],[0.2,1,3,10])
    print(f'\nBy observed mean count: | bin | routes | '+' | '.join(f'{a} offset' for a in A)+' |')
    for k,l in enumerate(['<0.2','0.2-1','1-3','3-10','>10']):
        w=yb==k; print(f'| {l} | {w.sum()} | '+' | '.join(f'{Z[a+"_off"][s][w].mean():+.2f}' for a in A)+' |')
