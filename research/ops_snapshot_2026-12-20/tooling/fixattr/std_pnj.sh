set -e
D=/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/stdcache_pnj; mkdir -p $D
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/meta.npz $D/meta.npz
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/MAP.npz $D/CUR.npz
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/cache/MAP.npz $D/COR.npz
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/cache/PNJ.npz $D/PNJ.npz
sed "s|^C = .*|C = '$D/'|" /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/massfx/status_table_args.py > /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/status_table_pnj.py
taskset -c 23-31 /home/breallis/houfin/venv/bin/python /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/status_table_pnj.py CUR=current COR=corrected PNJ=native_leaving_334
