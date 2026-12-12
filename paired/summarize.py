"""Recreate S4 from aggregate AUROCs. Pass --cells to use a fresh controlled-data run."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
cfg=json.loads(Path('design.json').read_text())
enc=cfg['encoders']
epnames=cfg['endpoints']
N=dict(ki67=196,lauren=168,lnm=194,lvi=191,pni=194)
specs=['M0','M1','M2','M3']
labels=['Tuned LR','Fixed LR (C=1)','PCA32 + tuned LR','Tuned linear SVM']
if '--cells' in sys.argv:
    rows=[]
    for ep in epnames:
        for e in enc:
            for i in range(200):
                a,b,r,auc,choices=json.loads((Path('cells')/f'{ep}_{e}_{i}.json').read_text())
                assert (ep,e,i)==(a,b,r)
                assert np.shape(choices)==(5,4) and all(x[1]==5 for x in choices)
                rows.append([a,b,r,*auc])
    pd.DataFrame(rows,columns=['Endpoint','Encoder','Repeat',*specs]).to_csv('partition_auroc.csv',index=False)
frame=pd.read_csv('partition_auroc.csv',float_precision='round_trip')
assert len(frame)==4000 and not frame.duplicated(['Endpoint','Encoder','Repeat']).any()
assert np.isfinite(frame[specs]).all().all() and ((frame[specs]>=0)&(frame[specs]<=1)).all().all()
pairs=np.array([(i,j) for i in range(200) for j in range(i+1,200)])
assert len(pairs)==19900
rows=[]
for ep in epnames:
    for m,s in enumerate(specs):
        auc=frame[frame.Endpoint==ep].pivot(index='Repeat',columns='Encoder',values=s).loc[range(200),enc].to_numpy()
        order=np.argsort(-auc,axis=1,kind='stable')
        ranks=order.argsort(axis=1)
        first=order[:,0]
        if m==0: ref=first
        counts=np.bincount(first,minlength=4)
        win=pd.Series(first).value_counts().index[0]
        means=auc.mean(axis=0)
        a,b=np.argsort(-means,kind='stable')[:2]
        signs=np.stack([np.sign(ranks[:,j]-ranks[:,i]) for i in range(4) for j in range(i+1,4)],axis=1)
        tau=(signs[pairs[:,0]]*signs[pairs[:,1]]).mean()
        ties=((auc==auc.max(axis=1,keepdims=True)).sum(axis=1)>1).sum()
        rows.append([ep,N[ep],s,labels[m],200,*means,enc[a],enc[b],means[a]-means[b],enc[win],counts[win]/2,tau,(first!=ref).sum()/2,ties,*counts])
cols=['Endpoint','N','Model','Specification','Partitions',*['Mean_AUROC_'+e for e in enc],'Mean_Leader','Mean_Runner_Up','Mean_AUROC_Gap','Most_Frequent_Winner','Win_Pct','Mean_Kendall_Tau','Winner_Change_vs_M0_Pct','Tied_First_Partitions',*['Wins_'+e for e in enc]]
df=pd.DataFrame(rows,columns=cols)
df.round(6).to_csv('Table_S4.csv',index=False)
print(df.iloc[:,[0,2,5,6,7,8,9,11,12,13,14,15,16]].round(4).to_string(index=False))
