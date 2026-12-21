#!/bin/bash
H=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
/home/breallis/houfin/venv/bin/python $H/herr/mkpm.py || exit 1
bash $H/fixattr/ro_one.sh HERRC270SPL0K02 $X/k02_mf2P.npz K02P 8-11,29-31 7 &
bash $H/fixattr/ro_one.sh HERRC270SPL0K02 $X/k02_mf2M.npz K02M 21-28 8 &
wait; ls -la $X/ro_K02P.npz $X/ro_K02M.npz
