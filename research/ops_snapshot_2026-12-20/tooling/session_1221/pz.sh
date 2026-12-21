/work/07980/bwa386/ls6/houfin/venv/bin/python - <<'P'
import numpy as np,json,math,os
S='/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_%s_F_gpu/'
def g(a,f): return np.load(S%a+f)
F={'leader':g('FINDWNS05','final_best_params.npz') if os.path.exists(S%'FINDWNS05'+'final_best_params.npz') else g('FINDWNS05','seg1/best_params.npz'),'first':g('4FNA','final_best_params.npz'),'second':g('4FNB','seg1/best_params.npz') ,'third':g('4FNC','seg2/best_params.npz')}
o=json.load(open('/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finspl0k02.json'))
def strip(x):
    if isinstance(x,dict): return {k:strip(v) for k,v in x.items() if not any(s in k for s in('comment','note','source','provenance','why','history')) and not (isinstance(v,str) and len(v)>90)}
    return x if not isinstance(x,list) or len(x)<14 else 'list%d'%len(x)
def find(x,p=''):
    if isinstance(x,dict):
        for k,v in x.items():
            if any(s in k for s in('disease','learned','leave','demograph','vital','intercept','depart','mean_prior','shape_prior','amplitude','field_corr')) : print(p+k,json.dumps(strip(v))[:1500])
            else: find(v,p+k+'.')
find(o)
sp=lambda x:math.log1p(math.exp(x)); sg=lambda x:1/(1+math.exp(-x))
for k in ('natk_dlog_common','natk_dlog_juv','natk_dlog_ad','natk_shape_z_juv','natk_shape_z_ad','lk_q_juv','lk_q_ad','lk_shape_q_juv','lk_shape_q_ad','n50_raw','disease_hill_n_raw','disease_rec_raw','disease_log_tau_rec','disease_mu_sev','disease_b_native_raw','disease_lag0','disease_log_k_half_counts','alpha_a','alpha_j','alpha_f','alpha_k','adult_res_rho','native_leave_juv','native_leave_ad','else_leave_juv','else_leave_ad','w_scale_raw','log_inv_total','depf_q_juv_b','depf_q_ad_b','live_effort_log_half','live_effort_logit_floor'):
    print('%-26s'%k,{n:np.ravel(d[k]).round(3).tolist() if k in d.files else None for n,d in F.items()})
P
