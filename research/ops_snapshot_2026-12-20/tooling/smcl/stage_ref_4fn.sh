B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc
cd $H; cp vi_task_4fnc.sh vi_task_4fnc_ref.sh
python3 - <<'P'
p='/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/vi_task_4fnc_ref.sh'; s=open(p).read()
s=s.replace('#!/bin/bash\n','#!/bin/bash\n# vi_task_4fnc_ref.sh (12-21): = vi_task_4fnc.sh for SMC reference comparison evals (rows 814/816/1163 protocol; ledger 1276): VI_MASS_OVR picks the reference,\n# SMC_FLOOR 1e-6 (as smc_4fn_run.sh), natal constants from the leader optimum (apc_4fn.npz, as the SMC).\n',1)
a='unset HMC_TAIL_PRIOR SMC_FIX_TAIL SMC_CAL SMC_TEST_IDENTITY_HESS SMC_FLOOR VI_SMC_FINAL'
assert a in s; s=s.replace(a, a+'\nexport SMC_FLOOR=1e-6 HOUFIN_NATAL_APC_LOAD=$B/inits/smc4fn/apc_4fn.npz',1)
b='MASS=$VR/ref/4FNC_mass.npz'; assert b in s; s=s.replace(b,'MASS=${VI_MASS_OVR:?}',1)
open(p,'w').write(s)
P
grep -n 'SMC_FLOOR=1e-6\|MASS=\|^B=' vi_task_4fnc_ref.sh; diff vi_task_dwns_ref.sh vi_task_4fnc_ref.sh | head -30
