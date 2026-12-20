cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
export FDN='manifold_factor[1],manifold_factor[4]' FDH='0.00001,0.0001,0.001'
bash fd_one.sh HERRC270 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim/HERRC270_from_rel.npz HERRC270_fd 20-31 12 > ../herr/fd_c270.log 2>&1 &
bash fd_one.sh HERRS50REL /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim/HERRS50REL_final.npz HERRS50REL_fd 8-11,13-19 11 > ../herr/fd_rel.log 2>&1 &
wait; echo both done
