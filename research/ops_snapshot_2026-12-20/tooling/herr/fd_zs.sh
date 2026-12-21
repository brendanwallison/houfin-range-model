#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02_hops/r3_seg2_215733.npz
export FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4"
bash $D/fd_one.sh HERRC270K02VZS11 $P fdZS11r3 8-11,13-16 8 &
bash $D/fd_one.sh HERRC270SPL0K02 $P fdZS0r3 17-24 8 &
bash $D/fd_one.sh HERRC270K02VZS5 $P fdZS5r3 25-31 7 &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for t in ['fdZS0r3','fdZS5r3','fdZS11r3']:
  try: fd=json.load(open(X+'rf_'+t+'.json'))['fd']; print(t,{k:round(v['total']) for k,v in fd.items()})
  except Exception as e: print(t,'ERR',e)"
