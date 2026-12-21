P=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
/home/breallis/houfin/venv/bin/python -I $P/fixattr/full_read.py 4FNA_F seg1 4FNA_seg1 "$(cat $P/ho4fna.txt)" | sed -n '22,30p' | cut -c1-140
grep -c MISSING /mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/FULLREAD_4FNA_F_seg1.md
