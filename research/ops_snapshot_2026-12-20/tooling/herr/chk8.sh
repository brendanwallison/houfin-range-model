VR=/scratch/07980/bwa386/houfin_vi/runs
for r in dwns_flow2_s1 dwns_flow2_s2; do ls -la $VR/$r | grep -v launch; done
/work/07980/bwa386/ls6/houfin/venv/bin/python -c "
import numpy as np,json
z=np.load('$VR/dwns_flow2_s1/draws.npz'); print({k:z[k].shape for k in z.files})
l=json.load(open('$VR/dwns_flow2_s1/labels.json')); print(list(l.keys())[:10])
"
