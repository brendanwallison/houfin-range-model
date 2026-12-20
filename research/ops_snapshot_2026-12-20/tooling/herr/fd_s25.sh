cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
export FDN='manifold_factor[1],manifold_factor[4]' FDH='0.00001,0.0001,0.001'
bash fd_one.sh HERRS25 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim/HERRS25_final.npz HERRS25_fd 8-11,13-31 23 > ../herr/fd_s25.log 2>&1; tail -1 ../herr/fd_s25.log
