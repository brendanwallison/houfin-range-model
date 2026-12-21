D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; cd $D
for f in fd_one.sh terms_one.sh ro_one.sh ho_auto2.sh; do
 grep -q 'VS0H0' $f && { echo "$f has it"; continue; }
 cp $f $f.bak_1221n
 awk '{print} /HERRC270K02VS0H10\)/{l=$0; gsub(/VS0H10/,"VS0H0",l); gsub(/ HOUFIN_HERR(_SCALE|_BASIS)?=[^ ";]*/,"",l); print l}' $f.bak_1221n > $f.new
 bash -n $f.new && echo "$f: $(diff $f.bak_1221n $f.new | cut -c1-420)"; mv $f.new $f
done
grep -n 'VS0H10' ho_auto2.sh | cut -c1-300; cat ../fr_any.sh; ls -la /mnt/e/Datasets/houfin/grid54/sandbox/ROLL | grep VS0H0
