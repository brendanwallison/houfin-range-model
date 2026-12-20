F=/work/07980/bwa386/ls6/houfin/research/takeover_claude/code_cand7jr5fl/src/model/age_priors.py
sed -i "2294,2295s/\bos\.environ/__import__('os').environ/g" $F; md5sum $F </dev/null
