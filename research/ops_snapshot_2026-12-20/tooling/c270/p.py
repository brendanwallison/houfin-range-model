import numpy as np,sys
for f in ['c270_live.npz','rel.npz','dw.npz']:
    try: d=np.load(f)
    except Exception as e: print(f,e); continue
    print('==',f)
    for k in sorted(d.files):
        if 'leave' in k or 'herr' in k or 'nat' in k.lower():
            v=d[k]; print(' ',k,v.shape, np.round(v.ravel()[:4],4) if v.size<=4 else f'rms {np.sqrt((v**2).mean()):.3f} max {abs(v).max():.2f}')
