# capacity with vs without the error correction at the fitted four-field point
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
$P - <<PY
import numpy as np
z=dict(np.load('$R/HERRC270SPL0K02_seg4.npz'))
for k in ('herr_a_raw','herr_g_raw'): z[k]=np.zeros_like(z[k])
np.savez('$R/4f_seg4_noerr.npz',**z)
F='$X/ro_roll_'
print('softplus link: K=log1p(exp(alpha_k+H)); H spread across land (2010-25 mean), field strengths')
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); gp=g['l1']==9
for nm,f in [('leader','FINDWNS05_F_seg1'),('4f .1 mid','HERRC270K02VS0H10_F_seg2'),('4f .5','HERRC270SPL0K02_F_seg4'),('split-on .1','HERRC270S10_F_seg5'),('split-on .5','HERRC270K02_F_seg2')]:
    d=np.load(F+f+'.npz'); T=d['K_flat'].shape[0]; K=d['K_flat'].reshape(T,-1)[64:92].mean(0); H=np.log(np.expm1(np.maximum(K,1e-6)))-float(np.ravel(d['s__alpha_k'])[0])
    print(f"{nm:12s} alpha_k {float(np.ravel(d['s__alpha_k'])[0]):+.2f} level {float(np.ravel(d['s__k_level_route_counts'])[0]):.1f} | w_scale {np.round(np.ravel(d['s__w_scale']),1)} | Plains H 10/50/90% {np.round(np.percentile(H[gp],[10,50,90]),1)} | elsewhere {np.round(np.percentile(H[~gp],[10,50,90]),1)} | err rms static {float(np.ravel(d['s__herr_static_rms'])[0]) if 's__herr_static_rms' in d.files else 0:.3f}")
PY
t=pt_4f_noerr
bash $S/fixattr/ro_one.sh HERRC270SPL0K02 $R/4f_seg4_noerr.npz $t 8-11,13-31 20 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 140); do [ -s $X/ro_$t.npz ] && break; sleep 4; done; sleep 15; pkill -f -- "run_$t( |$)" ) & wait
$P - <<PY
import numpy as np
X='$X/'; g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); gp=g['l1']==9; rows,cols=g['rows'],g['cols']
A=np.load(X+'ro_roll_HERRC270SPL0K02_F_seg4.npz'); B=np.load(X+'ro_$t.npz'); L=np.load(X+'ro_roll_FINDWNS05_F_seg1.npz'); sl=slice(64,92)
f=lambda d,k:d[k].reshape(d[k].shape[0],-1)[sl].mean(0); occ=gp&((A['mated'][:,rows,cols][sl]>=.5).mean(0)>=.5)&((L['mated'][:,rows,cols][sl]>=.5).mean(0)>=.5)
for lab,c in (('occupied Plains 1966-93',occ),('all Plains land',gp),('elsewhere',~gp)):
    print(lab,int(c.sum()),{k:(round(float(np.median(f(A,k)[c])),3),round(float(np.median(f(B,k)[c])),3),round(float(np.median(f(L,k)[c])),3)) for k in ('K_flat','Sa_flat','Sj_flat','Fmax_flat')},'(with, without correction, leader); K x20 = route counts')
PY
