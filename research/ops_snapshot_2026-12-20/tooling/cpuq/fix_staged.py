import glob, os
for f in sorted(glob.glob('/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/gpuq/staged/g*.sh')):
    t = os.path.basename(f)[4:-3]
    open(f, 'w').write(f"""#!/bin/bash
# staged 2026-11-11 (orchestrator): CPU-pool task {t} moved to the GPU (task file in runs/cpuq/tasks_gpu); segments resume via
# plan2.py; outputs on $SCRATCH (RUNDIR in the task file); cpuq/done marker; summaries via the local readout keeper.
export XLA_PYTHON_CLIENT_MEM_FRACTION=.45
bash /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/gpu_task.sh {t}
echo "rc $? $(date)"
""")
    print(f)
