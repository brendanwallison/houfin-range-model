import numpy as np, glob, pickle
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2fp/'
md=pickle.load(open(D+'metadata.pkl','rb')); yr=np.asarray(md['years'])
zf=glob.glob(D+'Z_gathered_*.dat')[0]
Z=np.memmap(zf,dtype=np.float32,mode='r'); nT=len(yr); n=Z.size//nT//64
if Z.size!=nT*n*64:
    Z=np.memmap(zf,dtype=np.float64,mode='r'); n=Z.size//nT//64
Z=np.asarray(Z).reshape(nT,n,64); print('Z',Z.shape,yr[0],yr[-1])
Zm=Z.mean(0)
# yardsticks in each of the 12 basis directions V
S='/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/c270/'
rng=np.random.default_rng(0)
for t,pf in [('k12','rel.npz'),('c270','c270_live.npz')]:
    B=np.load(F+f'herr_basis_{t}.npz'); Phi,V=B['Phi'],B['V']; sdS,sdD=B['sd_static'],B['sd_drift']
    ZV=Zm@V; spat=ZV.std(0)                       # cell-to-cell sd of habitat along each direction
    ch=(Z[-10:].mean(0)-Z[:10].mean(0))@V; chsd=ch.std(0)  # sd across cells of actual habitat change, first vs last decade
    P=np.load(S+pf); a=P['herr_a_raw']*.5*sdS; g=P['herr_g_raw']*.5*sdD
    fs=(Phi@a).std(0); fd=(Phi@g).std(0)          # fitted: static offset sd; drift = change over full tau range (1.0)
    pa=rng.standard_normal((40,)+a.shape)*.5*sdS; pg=rng.standard_normal((40,)+g.shape)*.5*sdD
    ps=np.mean([(Phi@x).std(0) for x in pa],0); pd=np.mean([(Phi@x).std(0) for x in pg],0)
    w=spat**2/ (spat**2).sum()
    def agg(x,ref): return float(np.sqrt(((x/ref)**2*w).sum()))
    print(f'{t}: prior static {agg(ps,spat):.3f} of spatial sd | fitted static {agg(fs,spat):.3f}')
    print(f'{t}: prior drift(whole period) {agg(pd,chsd):.3f} of actual change sd, {agg(pd,spat):.3f} of spatial sd | fitted drift {agg(fd,chsd):.3f} / {agg(fd,spat):.3f}')
    print('   actual change sd / spatial sd', agg(chsd,spat).__round__(3))
