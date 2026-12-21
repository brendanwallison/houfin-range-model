set -e
H=/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $H/vi_task_herr.sh $H/vi_task_herr.sh.bak_1219h; cp $H/vi_prep_mass_herr.py $H/vi_prep_mass_herr.py.bak_1219h; cp $J/order_extra $J/order_extra.bak_1219h
sed -i 's|export SMC_ALLOW_NEG=1 SMC_REF_MODE=1 SMC_REF_MAXITER=${SMC_REF_MAXITER:-50} SMC_DIR=$OUT VI_PREP_COPY=$MASS|export SMC_ALLOW_NEG=1 SMC_REF_MODE=1 SMC_REF_MAXITER=${SMC_REF_MAXITER:-50} SMC_DIR=$OUT VI_PREP_COPY=$MASS SMC_CAL=0 VI_PREP_UNCAL_OK=1  # 12-19 11:40: per-direction calibration = ~40k evals at n=19,423 (timed out 11:22); MF/flow learn scales|' $H/vi_task_herr.sh
grep -c "VI_PREP_UNCAL_OK" $H/vi_task_herr.sh
python3 - <<'P'
p='/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/vi_prep_mass_herr.py'
s=open(p).read()
old="    if os.environ.get('VI_PREP_COPY') and not stub:"
new="    row['uncalibrated_ok'] = bool(os.environ.get('VI_PREP_UNCAL_OK'))\n    if os.environ.get('VI_PREP_COPY') and (not stub or os.environ.get('VI_PREP_UNCAL_OK')):"
assert s.count(old)==1; s=s.replace(old,new); open(p,'w').write(s)
P
python3 -c "import ast;ast.parse(open('$H/vi_prep_mass_herr.py').read())" && echo syntax ok
awk 'NR==2{print "VIDWNS_MF3 VIH_HERRS50REL_PREP VIH_HERRS50_PREP VIH_HERRS50LO_PREP VIH_HERRS50REL_MF1 VIH_HERRS50_MF1 VIH_HERRS50LO_MF1";next}{print}' $J/order_extra.bak_1219h > $J/order_extra.tmp && mv $J/order_extra.tmp $J/order_extra
head -3 $J/order_extra
grep -n "smc_mass\|exists(mpath)" $H/vi_prep_mass_herr.py | head -3
