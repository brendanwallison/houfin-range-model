X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
ls -lat $X | grep s0h0
for f in $(ls -t $X/*s0h0* | head -4); do echo "== $f"; tail -n 14 "$f" | cut -c1-300; done
echo == running; ps -eo pid,etime,args | grep -E 'run_vs_|run_fd_|fd_par|fr_any' | grep -v grep | cut -c1-160
echo == compare with working case; cat $D/herr/noerr4f.sh | cut -c1-400
grep -n -A6 'VS0H10)' $D/fixattr/terms_one.sh | cut -c1-500
