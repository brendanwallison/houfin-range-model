import json, numpy as np, re
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
S = {l: json.loads(str(np.load(C + l + '.npz', allow_pickle=True)['scalars'])) for l in ('MAP', 'KA_F', 'KA_A7_F')}
keys = sorted(S['KA_F'].keys())
print(len(keys), 'keys; sample:', keys[:60])
pat = re.compile(r'leave|lampot_mean|C_med|sink|Runge|psi|res_share|breeder_share|occ_share', re.I)
for k in keys:
    if pat.search(k):
        v = [S[l].get(k) for l in S]
        if all(isinstance(x, (int, float)) for x in v):
            print(f'{k:55s} CAND2 {v[0]:9.4f}  KA {v[1]:9.4f}  A7 {v[2]:9.4f}')
