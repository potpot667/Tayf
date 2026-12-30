import json,hashlib,numpy as np,pandas as pd,tayf
from sklearn.ensemble import RandomForestClassifier as RF
from tayf.ml.train import CLASSIFIER_FEATURES as CF
from tayf.ml.classify import load_model
F=pd.read_csv('data/ml/synthetic_v1/features.csv'); I=pd.json_normalize([json.loads(l) for l in open('data/ml/synthetic_v1/index.jsonl')])
sc='seed' if 'seed' in I else None; print('unique seeds',I[sc].nunique() if sc else [c for c in I],len(I))
hs=[]; 
for l in F.label.unique():
    a=np.load(f'data/ml/synthetic_v1/iq_{l}.npy',mmap_mode='r'); hs+= [hashlib.md5(a[i].tobytes()).hexdigest() for i in range(len(a))]
print('unique windows',len(set(hs)),len(hs)); print('groups in >1 split',(F.groupby('group').split.nunique()>1).sum())
F['os']=F.fs_hz/F.obw_hz; F['ms']=4096/F.fs_hz; tr,va=F.split=='train',F.split=='val'; rows=[]
for nm,c in{'bandwidth + sample rate':['obw_hz','fs_hz'],'oversampling ratio':['os'],'airtime':['airtime'],'oversampling + airtime':['os','airtime'],'all bookkeeping':['obw_hz','fs_hz','os','airtime']}.items():
    m=RF(200,min_samples_leaf=5,n_jobs=3,random_state=0).fit(F[tr][c],F[tr].label); p=m.predict(F[va][c]); rows.append((nm,(p==F[va].label).mean())); print(rows[-1])
pd.DataFrame(rows,columns=['known only','accuracy']).to_csv('data/ml/dataset_design/shortcuts.csv',index=False)
m=load_model(); m=m[0] if isinstance(m,tuple) else m; v=F[va&(F.snr_db>=10)].copy(); v['ok']=m.classes_[m.predict_proba(v[CF].to_numpy(np.float32)).argmax(1)]==v.label
print(v.groupby(['label',pd.cut(v.os,[0,3.5,4.5,6,100])],observed=True).ok.agg(['mean','size']).unstack(0).T.round(2).to_string())
print(F.snr_est_db.lt(6).groupby(F.label).mean().round(2).to_dict())
R=pd.read_csv('data/ml/feature_eval/real_windows.csv'); R=R[(R.n==4096)&(R.snr_est_db>=6)]; t=F[tr]
print('real windows above strongest train',R.groupby('label').snr_est_db.apply(lambda s:(s>t.snr_est_db.quantile(.99)).mean())); print(t.groupby('label').snr_est_db.quantile(.99).round(1).to_dict())
o=[]
for l in('WBFM','OOK','GFSK'):
    a,r=t[(t.label==l)&(t.snr_est_db>=6)],R[R.label==l]
    for c in CF: q=a[c].quantile([.05,.5,.95]).to_numpy(); o.append(dict(label=l,feature=c,p5=q[0],p50=q[1],p95=q[2],real=r[c].median(),outside=((r[c]<q[0])|(r[c]>q[2])).mean()))
o=pd.DataFrame(o); o.to_csv('data/ml/dataset_design/gap.csv',index=False); print(o.pivot(index='feature',columns='label',values='outside').round(2).to_string())
