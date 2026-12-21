D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; cd $D; f=ho_auto2.sh; q="'"
awk -v q="$q" '{print} /HERRC270K02VS0H10\)/{l=$0; gsub(/VS0H10/,"VS0H0",l); gsub(" HOUFIN_HERR(_SCALE|_BASIS)?=[^ ;" q "]*","",l); print l}' $f.bak_1221n > $f.new
bash -n $f.new && mv $f.new $f && diff $f.bak_1221n $f
for g in fd_one.sh terms_one.sh ro_one.sh ho_auto2.sh; do bash -n $g && echo "$g ok $(grep -c 'VS0H0)' $g)"; done
sed -n '1,40p' ho_auto2.sh | cut -c1-200; tail -8 ho_auto2.sh | cut -c1-300
ls -d /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/*VS0H0* /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/*VS0H0*; ps -eo pid,etime,args | grep -E 'heldout|ho_auto2|score' | grep -v grep | cut -c1-140
