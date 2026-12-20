cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/chainjr || exit 1
{ cat mk_pars.py; } > /dev/null
ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cat > /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/mk_pars.py" < mk_pars.py || exit 1
sed '/^cat > \$B\/runs\/jr\/mk_pars.py$/d' pars_ov.sh | ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s
