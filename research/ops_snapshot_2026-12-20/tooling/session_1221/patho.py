import numpy as np,json,os
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); r,c=g['rows'],g['cols']; l1=g['l1']
P={'leader':'ro_roll_FINDWNS05_F_seg1','first':'ro_roll_4FNA_F_seg1','second':'ro_pt_4fnb2550','third':'ro_pt_4fnc2150'}
D={n:np.load(X+p+'.npz') for n,p in P.items() if os.path.exists(X+p+'.npz')}
d=list(D.values())[-1]; print({k:d[k].shape for k in d.files})
E={'66-93':slice(64,92),'10-25':slice(108,124)}
q=lambda v:' '.join('%7.2f'%x for x in np.percentile(v,[1,5,50,95,99]))
for dom,dm in (('Plains',l1==9),('All occupied',np.ones(l1.size,bool))):
  for e,sl in E.items():
    print('\n==',dom,e,' percentiles 1 5 50 95 99')
    for v in ('Sj_flat','Sa_flat','Fmax_flat','K_flat','lam'):
      for n,d in D.items():
        occ=dm&((d['mated'][:,r,c][sl]>=.5).mean(0)>=.5)
        f=lambda k:d[k].reshape(124,-1)[sl].mean(0)
        try: x=f(v) if v!='lam' else f('Sa_flat')+f('Sj_flat')*f('Fmax_flat')
        except KeyError: continue
        print('%-10s %-7s %s'%(v,n,q(x[occ])))
print('\nscalars'); 
for k in ('lk_mean_km_juv','lk_mean_km_ad','lk_shape_juv','lk_shape_ad','natk_mean_km_juv','natk_mean_km_ad','natk_shape_juv','natk_shape_ad','lk_gm_leaver_km_juv','lk_gm_leaver_km_ad','natk_gm_leaver_km_juv','natk_gm_leaver_km_ad','leave_real_nat_juv','leave_real_nat_ad','leave_real_out_juv','leave_real_out_ad','disp_real_km_nat_juv','disp_real_km_nat_ad','disp_real_km_out_juv','disp_real_km_out_ad','disp_mover_km_nat_juv','disp_mover_km_nat_ad','disp_mover_km_out_juv','disp_mover_km_out_ad','adult_res_rho','resident_share_nat','resident_share_out','disease_b_native','disease_hill_n','disease_k_half_route_counts','disease_rec','disease_tau_rec','disease_mu_sev','k_level_route_counts','field_corr_rho_sa','field_corr_rho_r','field_corr_rho_k','field_corr_rho_sj','field_corr_pair_sa-r','field_corr_pair_sa-k','field_corr_pair_sa-sj','field_corr_pair_r-k','field_corr_pair_r-sj','field_corr_pair_k-sj','w_scale'):
  print('%-28s'%k,{n:(np.ravel(d['s__'+k]).round(3).tolist() if 's__'+k in d.files else None) for n,d in D.items()})
