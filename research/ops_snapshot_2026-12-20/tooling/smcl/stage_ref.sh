B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; VR=/scratch/07980/bwa386/houfin_vi
cd $H; cp vi_task_dwns.sh vi_task_dwns_ref.sh
python3 - <<'P'
p='/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/vi_task_dwns_ref.sh'; s=open(p).read()
s=s.replace('#!/bin/bash\n','#!/bin/bash\n# vi_task_dwns_ref.sh (12-19): = vi_task_dwns.sh for SMC reference comparison evals (rows 814/816 protocol): VI_MASS_OVR picks the reference,\n# SMC_FLOOR 1e-6 (as smc_dwns_run.sh), natal constants loaded from the leader optimum (apc_dwns.npz, as the SMC).\n',1)
a='unset HMC_TAIL_PRIOR SMC_FIX_TAIL SMC_CAL SMC_TEST_IDENTITY_HESS SMC_FLOOR VI_SMC_FINAL'
assert a in s; s=s.replace(a, a+'\nexport SMC_FLOOR=1e-6 HOUFIN_NATAL_APC_LOAD=$B/inits/smcdwns/apc_dwns.npz',1)
b='MASS=$VR/ref/DWNS_mass.npz'; assert b in s; s=s.replace(b,'MASS=${VI_MASS_OVR:?}',1)
open(p,'w').write(s)
P
grep -n 'SMC_FLOOR=1e-6\|MASS=' vi_task_dwns_ref.sh
for t in FM:DWNS_flowmom_mean HE:DWNS_mass; do k=${t%%:*}; m=${t#*:}
cat > $J/staged/04_SCR_KAJR_SMCREF_$k\_gpu.task <<T
# 12-19 leader SMC reference comparison eval ($m, 1,000 draws, vi_fit laplace; ledger 1156; rows 814/816 protocol)
VI_CMD="VI_MASS_OVR=$VR/ref/$m.npz bash $H/vi_task_dwns_ref.sh laplace 1 dwns_laplace_$k"
VI_RES=$VR/runs/dwns_laplace_$k/result.json
T
cp $J/staged/04_SCR_KAJR_SMCREF_$k\_gpu.task $Q/; done
cat $Q/04_SCR_KAJR_SMCREF_FM_gpu.task
ls -la $VR/ref/DWNS_flowmom_mean.npz $VR/ref/DWNS_mass.npz
cp $J/order_extra $J/order_extra.bak_1219s; sed -i '1s/^/SMCREF_FM SMCREF_HE /' $J/order_extra; head -1 $J/order_extra
