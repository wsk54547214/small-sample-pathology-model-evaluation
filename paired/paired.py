"""Full-cohort paired analysis. See README for the input contract."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import time, warnings, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from scipy.linalg import eigh
from scipy.special import expit
warnings.simplefilter('error',ConvergenceWarning)
grid=[.001,.01,.05,.1,.5,1.,5.,10.]
seed=20261523
specs=['M0','M1','M2','M3']
def views(X,a,b):
    sc=StandardScaler().fit(X[a])
    x,z=sc.transform(X[a]),sc.transform(X[b])
    k,h=x@x.T,z@x.T
    # Thin PCA via the train-only Gram matrix. Project held-out rows.
    w,u=eigh(k,subset_by_index=(len(a)-32,len(a)-1))
    assert w[0]>1e-10
    return [(x,z),(u*np.sqrt(w),h@u/np.sqrt(w)),(k,h)]
def score(pair,y,m,c):
    x,z=pair
    if m==3:
        return SVC(kernel='precomputed',C=c,tol=1e-5).fit(x,y).decision_function(z)
    return LogisticRegression(C=c,max_iter=1500).fit(x,y).predict_proba(z)[:,1]
def run(t):
    ep,e,r=t
    file=Path('cells')/f'{ep}_{e}_{r}.json'
    if file.exists(): return
    with np.load(Path('inputs')/(ep+'.npz')) as z:
        X,y=z[e],z['y']
    out=np.full((4,len(y)),np.nan)
    choices=[]
    for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed+r).split(X,y)):
        loss=np.zeros((4,len(grid)))
        for it,iv in StratifiedKFold(3,shuffle=True,random_state=seed+10*r+f).split(X[tr],y[tr]):
            a,b=tr[it],tr[iv]
            vs=views(X,a,b)
            for m,v in zip([0,2,3],vs):
                for j,c in enumerate(grid):
                    val=score(v,y[a],m,c)
                    if m==3:
                        loss[m,j]+=np.maximum(0,1-(2*y[b]-1)*val).mean()
                    else:
                        p=np.clip(val,1e-6,1-1e-6)
                        loss[m,j]-=np.log(np.where(y[b]==1,p,1-p)).mean()
        cs=np.argmin(loss,axis=1)
        cs[1]=grid.index(1.)
        choices.append(cs.tolist())
        vs=views(X,tr,te)
        for m,v in enumerate([vs[0],*vs]):
            out[m,te]=score(v,y[tr],m,grid[cs[m]])
    assert np.isfinite(out).all()
    delta=out[:,y==1,None]-out[:,None,y==0]
    auc=((delta>0)+.5*(delta==0)).mean(axis=(1,2))
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps([ep,e,r,auc.tolist(),choices]))
    temp.replace(file)
if __name__=='__main__':
    Path('cells').mkdir(exist_ok=True)
    config=json.loads(Path('design.json').read_text())
    tasks=[(ep,e,r) for r in range(200) for ep in config['endpoints'] for e in config['encoders']]
    start=time.time()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        for i,_ in enumerate(pool.map(run,tasks)):
            if i%100==0 or i==3999: print(i+1,round(time.time()-start,1),flush=True)
