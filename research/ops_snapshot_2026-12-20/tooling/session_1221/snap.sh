set -e
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
D=/mnt/c/Dev/houfin-range-model/research/ops_snapshot_2026-12-20
mkdir -p $D/code $D/tooling
INC="--include=*/ --include=*.py --include=*.sh --include=*.json --include=*.yaml --include=*.yml --include=*.toml --include=*.md --include=*.txt --include=*.task --include=order_extra --exclude=*"
rsync -a --prune-empty-dirs --max-size=1m --exclude=__pycache__ --exclude='*.bak*' $INC $S/code_cand7jr5_finherr/ $D/code/
for d in fixattr chainjr smcl herr massfx gpuidle_remote c270; do [ -d $S/$d ] && rsync -a --prune-empty-dirs --max-size=1m --exclude=__pycache__ --exclude='*.bak*' --exclude='*.log' --exclude='*.out' $INC $S/$d/ $D/tooling/$d/; done
cp $S/gpuidle.sh $D/tooling/ 2>/dev/null || true
cd $D; find . -type f | wc -l; du -sh code tooling
grep -rlIiE 'password|passwd|api[_-]?key|secret|token=|BEGIN (RSA|OPENSSH)' . | head
