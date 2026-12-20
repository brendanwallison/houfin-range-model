import numpy as np, sys
sys.path.insert(0, r'C:/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/finalfig_lean'); import occ_rule as OR
E='E:/Datasets/houfin/grid54/sandbox/'
m=np.load(E+'FINALFIG_FP/cache/meta.npz',allow_pickle=True); l1=m['l1']; yrs=m['years'].astype(int); eras=[tuple(x) for x in m['eras']]
M={'cur':np.load(E+'FINALFIG_FP/cache/MAP.npz',allow_pickle=True),'cor':np.load(E+'FINALFIG_JR/cache/MAP.npz',allow_pickle=True),'fin':np.load(E+'FINALFIG_JR/cache/FIN.npz',allow_pickle=True),'dw':np.load(E+'FINALFIG_JR/cache/FINDW.npz',allow_pickle=True)}
R={'GP':l1==9,'ETF':l1==8,'West':np.isin(l1,[6,7,10,11,12,13])}
EE=[(i,e) for i,e in enumerate(eras) if e[0]>=1966]
def stats(D,ei,e,reg,cls):
    tt=(yrs>=e[0])&(yrs<=e[1]); o=OR.occupied(np.asarray(D['mated'],float),tt)&R[reg]
    lp=D[f'lampot_{e[0]}_{e[1]}']; den=D[f'den_{e[0]}_{e[1]}']
    c={'all':o,'sink':o&(lp<1),'marginal':o&(lp>=.9)&(lp<1.1)}[cls]
    w=np.asarray(D['Na'],float)[tt][:,c]; ws=w.sum()
    def bw(k): return (np.asarray(D[k],float)[tt][:,c]*w).sum()/ws
    imm=np.asarray(D['audit_immigrant_breeders'],float)[tt][:,c].sum()/np.asarray(D['audit_next_breeders'],float)[tt][:,c].sum()
    dw=den[c]
    return dict(n=c.sum(), dj=bw('audit_departure_p_juvenile'), da=bw('audit_departure_p_adult'), imm=imm,
        lam=(lp[c]*dw).sum()/dw.sum(), Sa=(D['Sa_era'][ei][c]*dw).sum()/dw.sum(), Sj=(D['Sj_era'][ei][c]*dw).sum()/dw.sum(), F=(D['Fmax_era'][ei][c]*dw).sum()/dw.sum())
out={}
for reg in R:
  for ei,e in EE:
    for cls in ('all','sink','marginal'):
      out[(reg,e,cls)]={k:stats(M[k],ei,e,reg,cls) for k in M}
for cls in ('sink','marginal','all'):
  for meas,lab in [('dj','Juvenile departure'),('da','Adult departure'),('imm','Immigrant share of breeders'),('F','Fecundity'),('Sa','Adult survival'),('Sj','Juvenile survival'),('lam','Potential growth'),('n','Cells')]:
    print(f'\n### {lab}, {cls} cells\n| region | era | pre-correction | corrected | FIN | FINDW |\n|---|---|---|---|---|---|')
    for reg in R:
      for ei,e in EE:
        v=[out[(reg,e,cls)][k][meas] for k in ('cur','cor','fin','dw')]
        print(f'| {reg} | {e[0]}-{e[1]} | '+' | '.join(f'{x:.3g}' for x in v)+' |')
