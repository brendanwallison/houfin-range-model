B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; F=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H25_F_gpu
cp -p $F/seg2/best_params.npz $F/snap.npz && python3 -c "
import zipfile;z=zipfile.ZipFile('$F/snap.npz');print('bad member',z.testzip(),len(z.namelist()))" && mv $F/snap.npz $F/final_best_params.npz
md5sum $F/final_best_params.npz; tail -1 $F/seg2/trace.jsonl | grep -oE '"(iteration|objective|gradient[a-z_0-9]*)": [0-9.e+-]+' | tr '\n' ' '; echo
touch $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VS0H25_F_gpu
for i in $(seq 14); do grep -q 'VS0H25_HO_gpu START' $J/roll.log && break; sleep 10; done; tail -2 $J/roll.log | cut -c1-330
ssh -n -o BatchMode=yes v330-014 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader'
