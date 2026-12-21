S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$S/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python; f=$R/LDRSW_i1780.npz
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINDWNS05SW_F_gpu/seg1/best_params.npz $f || exit 1; export NREP=1
bash $D/ro_one.sh FINDWNS05SW $f pt_ldrsw 8-11,13-19 10 > $X/log_wrap_pt_ldrsw.txt 2>&1 &
( for n in $(seq 200); do [ -s $X/ro_pt_ldrsw.npz ] && break; sleep 4; done; sleep 15; pkill -f -- "run_pt_ldrsw( |$)" ) &
bash $D/terms_one.sh FINDWNS05SW $f t_ldrsw 20-31 11 > $X/log_wrap_t_ldrsw.txt 2>&1 &
( for n in $(seq 260); do [ -s $X/rf_t_ldrsw.json ] && grep -q '"T"' $X/rf_t_ldrsw.json && break; sleep 3; done; sleep 2; pkill -f -- "run_t_ldrsw( |$)" ) & wait
$P -I - <<PY
import json,glob,numpy as np
T=json.load(open('$X/rf_t_ldrsw.json'))['T']; L=json.load(open(sorted(glob.glob('$X/rf_t_FINDWNS05*F.json')+glob.glob('$X/rf_t_FINDWNS05_final.json'))[0]))['T']
print('minus leader',{k:round(T[k]-L[k],1) for k in T if k in L and abs(T[k]-L[k])>.05},'data',round(T['total']-T['prior']-L['total']+L['prior'],1),'leader total',round(L['total'],1))
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); gp=g['l1']==9; r,c=g['rows'],g['cols']; sl=slice(64,92)
D={'leader':np.load('$X/ro_roll_FINDWNS05_F_seg1.npz'),'leader, other start':np.load('$X/ro_pt_ldrsw.npz'),'no error field':np.load('$X/ro_roll_HERRC270K02VS0H0_F_seg2.npz')}
fl=lambda d,k:d[k].reshape(124,-1)[sl].mean(0); occ=np.logical_and.reduce([gp&((d['mated'][:,r,c][sl]>=.5).mean(0)>=.5) for d in D.values()])
for n,d in D.items():
  a,j,F,K=(fl(d,k)[occ] for k in ('Sa_flat','Sj_flat','Fmax_flat','K_flat')); N=d['Na_grid'][:,r,c][sl].mean(0)[occ]
  print(n,int(occ.sum()),'Sj %.3f Sa %.3f Sj/Sa %.2f F %.2f K %.1f N/K %.3f sinks(occ) %.2f'%(np.median(j),np.median(a),np.median(j/a),np.median(F),20*np.median(K),np.median(N/K),np.mean(a+j*F<1)))
PY
