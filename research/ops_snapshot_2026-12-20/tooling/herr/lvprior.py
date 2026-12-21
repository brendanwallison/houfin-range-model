import numpy as np
from scipy.stats import invgamma, norm
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/ro_roll_'
import re
src=open('/mnt/c/Dev/houfin-range-model/src/model/age_priors.py').read()
print(re.findall(r'.*LEAVE_RATIO_(?:MU|SD) *=.*',src))
for ak,b in (('juv',2.475),('ad',.99)):
    d=invgamma(10,scale=b); print('intro',ak,'IG 5/50/95%',np.round(d.ppf([.05,.5,.95]),3))
for nm,f in [('leader','FINDWNS05_F_seg1'),('split_on_.5','HERRC270K02_F_seg2'),('split_on_.1','HERRC270S10_F_seg5'),('4f_final','HERRC270SPL0K02_F_seg4'),('4f_k1','HERRC270K02VS0K1_F_seg1'),('4f_.1_mid','HERRC270K02VS0H10_F_seg2')]:
    d=np.load(F+f+'.npz'); g=lambda k: float(np.ravel(d['s__'+k])[0]); o=[]
    for ak,b in (('juv',2.475),('ad',.99)):
        x=g(f'leave_real_out_{ak}'); o.append(f"{ak}: intro {x:.3f} (IG pct {100*invgamma(10,scale=b).cdf(x):.1f}, -logp above mode {invgamma(10,scale=b).logpdf(b/11)-invgamma(10,scale=b).logpdf(x):.1f}) nat {g(f'leave_real_nat_{ak}'):.3f} logratio {g(f'leave_real_logratio_{ak}'):+.2f}")
    print(f'{nm:12s}',' | '.join(o),'| nat juv settle ratio',round(g('leave_real_ratio_nat_juv'),2),'nat kernel mean km',round(g('natk_mean_km_juv'),1),'own-cell',round(g('natk_own_juv'),3),'depart',round(g('native_depart_juv'),3),'L',round(g('native_leave_juv'),3))
