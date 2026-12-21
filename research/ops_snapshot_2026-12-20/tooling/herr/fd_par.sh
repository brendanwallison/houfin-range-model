#!/bin/bash
# fd_par.sh ARM PARAMS TAG [cores:threads x3] : knife-edge test, one process per direction (parallel); prints merged slopes
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
A=$1; P=$2; T=$3; C=(${4:-8-11,13-15:7} ${5:-16-23:8} ${6:-24-31:8}); F=("manifold_factor[2]" "manifold_factor[0]" "manifold_factor[12]")
for i in 0 1 2; do IFS=: read co th <<< "${C[$i]}"; FDN="${F[$i]}" FDH="1e-5,1e-4" bash $S/fixattr/fd_one.sh $A $P ${T}_$i $co $th & done; wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for i in range(3):
  try: print('$T',{k:round(v['total']) for k,v in json.load(open(X+'rf_${T}_%d.json'%i)).get('fd',{}).items()})
  except Exception as e: print('$T',i,e)"
