"""Recompute the smaller patient subsets from the same endpoint inputs as paired.py."""
from paired import *
from sklearn.model_selection import StratifiedShuffleSplit
def fit(task):
    ep,n,start,stop=task
    dest=Path('chunks')/f'{ep}_{n}_{start}.csv'
    if dest.exists():return
    s=20261123+[50,75,100,150].index(n)*100
    seeds=np.random.default_rng(s).integers(0,10**7,size=200)
    enc=json.loads(Path('design.json').read_text())['encoders']
    with np.load('inputs/'+ep+'.npz') as z:
        yy=z['y']
        feats=[z[e] for e in enc]
    data=[]
    for r in range(start,stop):
        ix,_=next(StratifiedShuffleSplit(n_splits=1,train_size=n,random_state=int(seeds[r])).split(np.zeros(len(yy)),yy))
        y=yy[ix]
        folds=list(StratifiedKFold(5,shuffle=True,random_state=s+r).split(ix,y))
        for e,full in zip(enc,feats):
            x=full[ix]
            oof=np.full(n,np.nan)
            for j,(tr,te) in enumerate(folds):
                loss=np.zeros(len(grid))
                for it,iv in StratifiedKFold(3,shuffle=True,random_state=s+10*r+j).split(tr,y[tr]):
                    a,b=tr[it],tr[iv]
                    sc=StandardScaler().fit(x[a])
                    pair=(sc.transform(x[a]),sc.transform(x[b]))
                    for k,c in enumerate(grid):
                        p=np.clip(score(pair,y[a],0,c),1e-6,1-1e-6)
                        loss[k]-=np.log(np.where(y[b]==1,p,1-p)).mean()
                sc=StandardScaler().fit(x[tr])
                oof[te]=score((sc.transform(x[tr]),sc.transform(x[te])),y[tr],0,grid[np.argmin(loss)])
            assert np.isfinite(oof).all()
            dif=oof[y==1,None]-oof[None,y==0]
            m=(dif>0)+.5*(dif==0)
            data.append([ep,n,r,e,m.mean(),m.mean(axis=1).mean()])
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(data,columns=['Endpoint','N','Repeat','Encoder','M0','ByPositive']).to_csv(tmp,index=False)
    tmp.replace(dest)
if __name__=='__main__':
    Path('chunks').mkdir(exist_ok=True)
    cfg=json.loads(Path('design.json').read_text())
    tasks=[(ep,n,r,r+5) for r in range(0,200,5) for ep in cfg['endpoints'] for n in [150,100,75,50]]
    t=time.time()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        for j,_ in enumerate(pool.map(fit,tasks)):
            if j%40==0 or j==799:print(j+1,round(time.time()-t,1),flush=True)
    pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(Path('chunks').glob('*.csv'))]).to_csv('subset_auroc.csv',index=False)
