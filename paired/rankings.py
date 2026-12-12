"""Rebuild the learning-curve rankings and check S4 using partition summaries."""
import pandas as pd, numpy as np, json
from pathlib import Path
cfg=json.loads(Path('design.json').read_text())
enc=cfg['encoders']
sub=pd.read_csv('subset_auroc.csv',float_precision='round_trip')
full=pd.read_csv('partition_auroc.csv',float_precision='round_trip')
s4=pd.read_csv('Table_S4.csv')
t=pd.read_csv('precision.csv')
assert len(sub)==16000 and len(full)==4000 and len(t)==25
for i,row in t.iterrows():
    ep,n=row.Endpoint,row.Sample_Size_n
    top=n==row.Max_Available_N
    src=full if top else sub[sub.N==n]
    v=src[src.Endpoint==ep].pivot(index='Repeat',columns='Encoder',values='M0').loc[range(200),enc].values
    assert v.shape==(200,4) and np.isfinite(v).all()
    o=np.argsort(-v,axis=1,kind='stable')
    win=pd.Series(o[:,0]).value_counts()
    ranks=o.argsort(axis=1)
    s=np.stack([np.sign(ranks[:,b]-ranks[:,a]) for a in range(4) for b in range(a+1,4)],1)
    pair_tau=(s@s.T)[np.triu_indices(200,1)]/6
    assert len(pair_tau)==19900
    tau=pair_tau.mean()
    means=v.mean(axis=0)
    a,b=np.argsort(-means,kind='stable')[:2]
    diff=means[a]-means[b]
    within=(np.sort(v,axis=1)[:,-1]-np.sort(v,axis=1)[:,-2]).mean()
    t.at[i,'Most_Frequent_Top1_Encoder']=enc[win.index[0]]
    t.at[i,'Top1_Selection_Frequency_Pct']=win.iloc[0]/2
    t.at[i,'Mean_Pairwise_Kendall_Tau']=round(tau,4)
    t.at[i,'Mean_AUROC_Leader_Encoder']=enc[a]
    t.at[i,'Mean_AUROC_Rank2_Encoder']=enc[b]
    t.at[i,'Mean_AUROC_Rank1_Minus_Rank2_Gap']=round(diff,4)
    t.at[i,'Mean_Within_Evaluation_Top1_Minus_Top2_Gap']=round(within,4)
    if top:
        r=s4[(s4.Endpoint==ep)&(s4.Model=='M0')].iloc[0]
        assert abs(r.Mean_Kendall_Tau-tau)<5.01e-7 and r.Win_Pct==win.iloc[0]/2
        assert r.Most_Frequent_Winner==enc[win.index[0]] and r.Mean_Leader==enc[a]
base=['Endpoint','Sample_Size_n','Max_Available_N','Evaluations_Per_Cell','Perturbation_Mechanism','Mean_All4_CI95_Width']
t=t[base+list(t.columns[7:])+['Top_vs_Bottom_DeLong_p05_Rate_Pct']]
assert t.shape==(25,14) and not t.isna().any().any()
t.to_csv('Table_S2.csv',index=False,encoding='utf-8-sig')
