# Ops snapshot, 2026-12-20

This is a copy of the model code and run tooling as deployed on 2026-12-20. It is here so the work can move to another machine. Nothing in this folder is imported by the repo.

## code/

This is the newest deployed candidate tree (`code_cand7jr5_finherr`): src/, scripts/, config/ (including the overlays) and research/. Scripts, configs and docs only; no npz files, logs, or files over 1 MB. It is the tree the current TACC fits run, and it includes:

- the error field (HERR; `herr_basis_c270.npz` lives on TACC, not here)
- the split-readout switch
- the native-range disease map (`HOUFIN_DIS_NATW`)
- the regional disease-severity switch (`HOUFIN_NO_WSEV`)
- `deviation_sd_fields`

The repo's own src/ is older and differs in 49 files. Moving this code into src/ is a separate decision that has not been made yet.

The authoritative copies are on TACC: `$B=/work/07980/bwa386/ls6/houfin/research/takeover_claude`. The base code is under `$B/refit1202/finch/` and the overlays under `$B/refit1202/finch/scr/ov`.

## tooling/

| Folder | What it holds |
|---|---|
| fixattr/ | the standard read: `full_read.py` (all 5 items vs FINDW05 and the leader); `vsany.sh` (withheld comparison); `terms_one.sh` / `fd_one.sh` / `ro_one.sh` (data/prior terms, readouts); `ro_loop.sh` (per-segment readout loop); `ho_auto2.sh` (withheld auto-scorer); local overlays `OV_*_local.json` |
| chainjr/ | dev-job roll lanes: `roll.sh`, `plan2.py` (lane planner + stall rule), `resub_loop.sh` (keeps dev jobs requested) |
| smcl/ | SMC-HMC launch, staging and watcher scripts (`w_dwns.sh`), plus SPL0K02 staging (`k02*.sh`) |
| herr/ | error-field start checks, overlay builders (`mk_k02.py`), terms scripts |
| massfx/, gpuidle_remote/, gpuidle.sh | idle-GPU alarm |
| c270/ | coarse basis build script |

## Hard-coded paths

154 scripts hard-code the old session scratch folder, `/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad`. On a new machine, copy `tooling/` somewhere and rewrite that prefix with sed, for example:

```
grep -rlI 1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad . | xargs sed -i 's#/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad#NEWROOT#g'
```

TACC access goes through an ssh ControlMaster socket, `~/.ssh/cm-tacc` with host alias `tacc`, opened by the user. The scripts run under WSL bash and use `ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s < script.sh`. Run `sed -i 's/\r$//'` on any script edited on Windows.

## Loops that ran on the desktop

TACC jobs keep running without these loops. What stops without them is resubmission, readouts and alarms. Start each one in the background from WSL:

```
bash fixattr/ro_loop.sh            # per-segment readouts
bash fixattr/ho_auto2.sh           # withheld auto-scoring when HO twins finish
bash chainjr/resub_loop.sh         # dev-job resubmission
bash smcl/w_dwns.sh                # leader SMC watcher (jobs 3696457/3696458)
bash gpuidle.sh                    # idle-GPU alarm
```

## State on 2026-12-20

- The ledger is `research/experiments/TEST_LEDGER_2026-11-25.md`, latest row 1169.
- SPL0K02 (split off, all four private fields sd .2) is restarting its full-data fit after a false stop.
- S10 (error-field scale .1) is finishing.
- The leader SMC legs are pending.
