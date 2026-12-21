"""full_read.py ARM_TASK SEG TERMS_TAG [HO_LINE] (12-19): the STANDARD read set for one finished fit, vs the previous leader FINDWNS05 and the leader 4FN (4FNC_F, ledger 1246).
Items (houfin-read-results-on-landing): 1 in-sample data/prior split (terms_one rf_t_<TERMS_TAG>.json); 2 withheld line (pass vsany.sh output, else PENDING);
3 all four movement groups (realised leaving + distance, kernel means/shapes); 4 Plains sinks land/occupied/breeders by era; 5 Plains capacity regulation
(N/K + median capacity on shared occupied cells, 1966-93); plus Plains vital rates. A missing item prints MISSING - never silently skipped."""
import json, re, sys, os, numpy as np
R = '/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'; F = '/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
arm, seg, tt = sys.argv[1], sys.argv[2], sys.argv[3]; ho = sys.argv[4] if len(sys.argv) > 4 else None
BASES = [('prev leader', 'FINDWNS05_F', 'seg1', 'FINDWNS05_final'), ('leader', '4FNC_F', 'seg2', '4fncfinal')]   # 12-21: leader = simplified four-field model (ledger 1246)
ARMS = BASES + [(arm, arm, seg, tt)]
def md(a, s):
    p = f'{R}04_SCR_KAJR_{a}_gpu/{s}.md'
    return open(p, encoding='utf-8').read() if os.path.exists(p) else None
out = [f'# Full read: {arm} {seg}']
# 1 data / prior split
T = {}
for nm, a, s, t in ARMS:
    p = F + f'rf_t_{t}.json'; T[nm] = json.load(open(p))['T'] if os.path.exists(p) else None
out.append('\n## 1. In-sample terms (data = total - prior)')
if T[arm] is None: out.append('MISSING terms file rf_t_%s.json' % tt)
else:
    ks = [k for k in T[arm] if any(T[n] and abs(T[n].get(k, 0) or 0) > 0 for n in T) and k != 'total']
    out.append('| term | ' + ' | '.join(T) + f' | {arm}-prev leader | {arm}-leader |'); out.append('|---' * (len(T) + 3) + '|')
    for k in ks + ['total']:
        v = [(T[n] or {}).get(k, float('nan')) or 0 for n in T]; out.append(f'| {k} | ' + ' | '.join(f'{x:.1f}' for x in v) + f' | {v[2]-v[0]:+.1f} | {v[2]-v[1]:+.1f} |')
    d = [T[n]['total'] - T[n]['prior'] for n in T]; out.append(f'| DATA (total-prior) | ' + ' | '.join(f'{x:.1f}' for x in d) + f' | {d[2]-d[0]:+.1f} | {d[2]-d[1]:+.1f} |')
# 2 withheld
out.append('\n## 2. Withheld'); out.append(ho if ho else 'PENDING (withheld twin not scored) - must be added before any verdict')
# 3 movement
out.append('\n## 3. Movement, all four groups')
M = {}
for nm, a, s, t in ARMS:
    x = md(a, s); M[nm] = {}
    if x and '## Movement and other scalars' in x:
        for l in x.split('## Movement and other scalars')[1].splitlines():
            m = re.match(r'\| (\S+) \| ([^|]+) \|', l)
            if m: M[nm][m.group(1)] = m.group(2).strip()
keys = ['leave_real_nat_juv', 'leave_real_nat_ad', 'leave_real_out_juv', 'leave_real_out_ad', 'disp_real_km_nat_juv', 'disp_real_km_nat_ad',
        'disp_real_km_out_juv', 'disp_real_km_out_ad', 'leave_pop_nat_ad', 'leave_pop_out_ad', 'lk_mean_km_juv', 'lk_mean_km_ad', 'lk_shape_juv', 'lk_shape_ad',
        'natk_mean_km_juv', 'natk_mean_km_ad', 'natk_shape_z_juv', 'natk_shape_z_ad', 'n50_raw']
out.append('| quantity | ' + ' | '.join(M) + ' |'); out.append('|---' * (len(M) + 1) + '|')
for k in keys: out.append(f'| {k} | ' + ' | '.join(M[n].get(k, 'MISSING') for n in M) + ' |')
# 4 sinks
out.append('\n## 4. Great Plains sinks (share of land / of occupied / of breeders), own columns')
out.append('| era | ' + ' | '.join(n for n, *_ in ARMS) + ' |'); out.append('|---' * (len(ARMS) + 1) + '|')
S = {}
for nm, a, s, t in ARMS:
    x = md(a, s); S[nm] = {}
    if x:
        sec = x.split('## Great Plains: habitat sinks')[1].split('##')[0]
        for l in sec.splitlines():
            c = [y.strip() for y in l.split('|')]
            if len(c) > 7 and re.match(r'\d{4}-\d{4}', c[1]): S[nm][c[1]] = f'{c[2]}/{c[4]}/{c[6]}'
for era in ['1951-1965', '1966-1993', '1994-2009', '2010-2025']: out.append(f'| {era} | ' + ' | '.join(S[n].get(era, 'MISSING') for n in S) + ' |')
# 5 capacity regulation + vital rates
out.append('\n## 5. Plains regulation, 1966-93, cells occupied in all three')
g = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); rows, cols = g['rows'], g['cols']; gp = g['l1'] == 9; sl = slice(64, 92); D = {}
for nm, a, s, t in ARMS:
    p = F + f'ro_roll_{a}_{s}.npz'
    if not os.path.exists(p): out.append(f'{nm}: MISSING {p}'); continue
    d = np.load(p); TT = d['K_flat'].shape[0]; sc = float(d['s__k_level_route_counts']) / float(d['s__k_level'])
    K = d['K_flat'].reshape(TT, -1)[sl].mean(0); N = d['Na_grid'][:, rows, cols][sl].mean(0); occ = gp & ((d['mated'][:, rows, cols][sl] >= .5).mean(0) >= .5)
    Sa, Sj, Fm = (d[k].reshape(TT, -1)[sl].mean(0) for k in ('Sa_flat', 'Sj_flat', 'Fmax_flat')); D[nm] = (K, N, sc, occ, Sa, Sj, Fm)
if len(D) == 3:
    c = np.logical_and.reduce([v[3] for v in D.values()]); out.append(f'shared cells {int(c.sum())}')
    out.append('| arm | N/K median | capacity median (route counts) | adult surv | juv surv | fecundity max | growth<1 share |'); out.append('|---' * 7 + '|')
    for nm, (K, N, sc, occ, Sa, Sj, Fm) in D.items():
        lam = Sa + Sj * Fm
        out.append(f'| {nm} | {np.median(N[c]/K[c]):.3f} | {np.median(K[c]*sc):.2f} | {np.median(Sa[c]):.3f} | {np.median(Sj[c]):.3f} | {np.median(Fm[c]):.2f} | {np.mean(lam[c]<1):.2f} |')
txt = '\n'.join(out); print(txt)
open(F + f'FULLREAD_{arm}_{seg}.md', 'w').write(txt)
