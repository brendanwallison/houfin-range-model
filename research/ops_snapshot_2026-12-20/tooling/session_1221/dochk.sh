#!/bin/bash
# start check of 4FNDO (leaver-distance prior sd .1) at 4FNC final, beside the unchanged model
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; f=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/4FNC_final.npz
while pgrep -f 'fd_par[.]sh 4FNC' >/dev/null; do sleep 5; done
bash $S/fixattr/terms_one.sh 4FNDO $f vs_4fndo 8-11,13-19 11 > $X/log_wrap_vs_4fndo.txt 2>&1 &
bash $S/fixattr/terms_one.sh 4FNC $f t_4fncfinal 20-31 11 > $X/log_wrap_t_4fncfinal.txt 2>&1 &
for n in $(seq 200); do grep -q '"T"' $X/rf_vs_4fndo.json 2>/dev/null && grep -q '"T"' $X/rf_t_4fncfinal.json 2>/dev/null && break; sleep 3; done
/home/breallis/houfin/venv/bin/python -c "
import json
for t in ('vs_4fndo','t_4fncfinal'):
  T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,'total',round(T['total'],2),'prior',round(T['prior'],2),'oor',round(T['oor'],2))"
