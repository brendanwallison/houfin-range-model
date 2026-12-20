import numpy as np,sys
D=np.load(sys.argv[1],allow_pickle=True); ks=list(D.keys()); print(len(ks)); print([k for k in ks if any(s in k.lower() for s in ('audit','depart','immig','leav','lampot','mated'))])
