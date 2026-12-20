import numpy as np, sys
sys.path.insert(0, r'C:/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/finalfig_lean'); import occ_rule as OR
E='E:/Datasets/houfin/grid54/sandbox/'
m=np.load(E+'FINALFIG_FP/cache/meta.npz',allow_pickle=True); l1=m['l1']; yrs=m['years'].astype(int)
for lab,f in [('pre','FINALFIG_FP/cache/MAP.npz'),('cor','FINALFIG_JR/cache/MAP.npz'),('FIN','FINALFIG_JR/cache/FIN.npz'),('FINDW','FINALFIG_JR/cache/FINDW.npz')]:
  D=np.load(E+f,allow_pickle=True)
  for e in [(1966,1993),(2010,2025)]:
    tt=(yrs>=e[0])&(yrs<=e[1]); land=(l1==9); o=OR.occupied(np.asarray(D['mated'],float),tt)&land; s=o&(D[f'lampot_{e[0]}_{e[1]}']<1)
    Na=np.asarray(D['Na'],float)[tt].sum(0)
    print(lab,e,'GP land %.3f occ %.3f breeders %.3f  occupied cells %d'%(s.sum()/land.sum(), s.sum()/o.sum(), Na[s].sum()/Na[o].sum(), o.sum()))
