p = '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/screen/armcfg.sh'
s = open(p).read(); L = s.split('\n')
i = [k for k, l in enumerate(L) if '|KA_MVB1c_HO) LRF=' in l]; assert len(i) == 1; i = i[0]
names = '|'.join(f'KA_{a}{v}' for a in ('MVA1B1R', 'MVA1R', 'MVA1B1D', 'MVA1B1RD') for v in ('_F', '', '_HO'))
L[i] = L[i].replace('|KA_MVB1c_HO) LRF=', '|KA_MVB1c_HO|' + names + ') LRF=')
assert L[i].rstrip().endswith(';;')
L[i] = L[i].rstrip()[:-2] + ('; case $core in KA_MVA1B1R|KA_MVA1R|KA_MVA1B1RD) export HOUFIN_LEAVE_RATIO=1 SCR_CODE=$SP/code_cand5;; esac;'
                            ' case $core in KA_MVA1B1D|KA_MVA1B1RD) export HOUFIN_DISP_ORDER=1 SCR_CODE=$SP/code_cand5;; esac;;')
j = [k for k, l in enumerate(L) if 'unset HOUFIN_NATK ' in l]; assert len(j) == 1
L[j[0]] = L[j[0]] + ' HOUFIN_LEAVE_RATIO HOUFIN_DISP_ORDER'
open(p, 'w').write('\n'.join(L)); print('ok')
