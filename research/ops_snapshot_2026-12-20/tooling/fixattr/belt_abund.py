import numpy as np, sys
sys.path.insert(0, r'C:/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/finalfig_lean'); import occ_rule as OR
E='E:/Datasets/houfin/grid54/sandbox/'
m=np.load(E+'FINALFIG_FP/cache/meta.npz',allow_pickle=True); l1,lat=m['l1'],m['lat']; yrs=m['years'].astype(int)
A=np.load(E+'FINALFIG_FP/cache/MAP.npz',allow_pickle=True); B=np.load(E+'FINALFIG_JR/cache/MAP.npz',allow_pickle=True)
belt=(l1==9)&(lat>=36)&(lat<44)
print('| era | cells | median growth, current | median growth, corrected | breeders, current | breeders, corrected | ratio |')
print('|---|---|---|---|---|---|---|')
for e in ('1966_1993','2010_2025'):
    y0,y1=map(int,e.split('_')); tt=(yrs>=y0)&(yrs<=y1)
    oA=OR.occupied(np.asarray(A['mated'],float),tt); oB=OR.occupied(np.asarray(B['mated'],float),tt)
    lA,lB=A['lampot_'+e],B['lampot_'+e]; dA,dB=A['den_'+e],B['den_'+e]
    for lab,mk in (('flipped sink->viable',belt&oA&oB&(lA<1)&(lB>=1)),('all occupied belt',belt&oA&oB)):
        print(f'| {e} {lab} | {mk.sum()} | {np.median(lA[mk]):.2f} | {np.median(lB[mk]):.2f} | {dA[mk].sum():.4g} | {dB[mk].sum():.4g} | {dB[mk].sum()/dA[mk].sum():.3f} |')
