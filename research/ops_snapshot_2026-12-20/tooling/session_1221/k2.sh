s=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VK2_F_gpu/seg1; ls $s
python3 -c "
import numpy as np,glob
f=[x for x in glob.glob('$s/*.npz') if 'best' in x][0]; z=np.load(f); print(f); print({k:np.ravel(z[k])[:3] for k in z.files if 'allee' in k or 'n50' in k})"
