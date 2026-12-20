cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/chainjr || exit 1
for f in arms.slurm arms_both.slurm chain.sh; do ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cat > /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/$f" < $f || exit 1; done
ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s < submit_arms.sh
