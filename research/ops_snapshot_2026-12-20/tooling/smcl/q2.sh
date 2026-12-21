J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/order_extra $J/order_extra.bak_1220d
sed -i '1s/^HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F /HERRC270K02VP01_F HERRC270K02VK2_F HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F /' $J/order_extra; head -1 $J/order_extra
python3 -c "import numpy as np; z=np.load('/scratch/07980/bwa386/houfin_cpuq/SCR/K02_hops_r3_seg2_215733.npz'); print([(k, z[k].shape) for k in z.files if 'herr' in k])"
