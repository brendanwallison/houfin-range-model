set -e
D=/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/stdcache_f280; mkdir -p $D
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/meta.npz $D/meta.npz
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/MAP.npz $D/CUR.npz
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/cache/MAP.npz $D/COR.npz
ln -sf /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/cache/F280.npz $D/F280.npz
sed "s|^C = .*|C = '$D/'|" /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/massfx/status_table_args.py > /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/status_table_f280.py
nice -n 10 taskset -c 24-28 /home/breallis/houfin/venv/bin/python /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/status_table_f280.py CUR=current COR=corrected F280=280_founders
