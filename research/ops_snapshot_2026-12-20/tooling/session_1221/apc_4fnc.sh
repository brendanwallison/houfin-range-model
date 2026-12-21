#!/bin/bash
# frozen adult-banding constants of the simplified model at its third solution (sampler input; recipe = apc_dwns.sh, ledger 1155)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN; mkdir -p $V
while pgrep -f 'dochk[.]sh' >/dev/null; do sleep 4; done
E=$(grep -m1 '^ *4FNA|' $D/terms_one.sh | sed -E 's/.*E="([^"]*)".*/\1/'); t=t_4FNC_apcsave; rm -f $X/rf_$t.json
bash $D/intromix_run2.sh $t 8-11,13-31 16 IMX_STAGES=terms HOUFIN_FLOOR_N50=10 RF_MT=0 IMX_INIT=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/4FNC_final.npz HOUFIN_NATAL_APC_SAVE=$V/apc_4fn.npz $E > $X/log_wrap_$t.txt 2>&1 & pid=$!
for i in $(seq 180); do grep -q '"T"' $X/rf_$t.json 2>/dev/null && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)"; wait $pid
ls -la $V/apc_4fn.npz; /home/breallis/houfin/venv/bin/python -c "
import json,numpy as np; print('total',round(json.load(open('$X/rf_$t.json'))['T']['total'],2)); z=np.load('$V/apc_4fn.npz'); print({k:(z[k].shape,float(np.mean(z[k])) if z[k].dtype.kind=='f' else str(z[k])[-60:]) for k in z.files})"
