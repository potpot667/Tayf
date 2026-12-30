import numpy as np,pandas as pd,tayf
from tayf.ml import dataset_lab as dl
from tayf.ml.train import CLASSIFIER_FEATURES as CF
from sklearn.ensemble import HistGradientBoostingClassifier as H
pd.set_option('display.width',250,'display.max_columns',50)
F=pd.read_csv('data/ml/synthetic_v1/features.csv'); o=F[F.label=='OFDM']; print('OFDM fs>20M',(o.fs_hz>2e7).mean(),'obw>5M',(o.obw_hz>5e6).mean()); print('any class fs>20M',(F.fs_hz>2e7).groupby(F.label).mean().loc[lambda s:s>0])
S=pd.read_csv('data/ml/feature_eval/real_signals.csv'); w=S[S.label=='WBFM'].assign(mhz=lambda d:(d.f/1e5).round()/10); early=set(w[~w.session.str[:5].isin(['26-12','18-12'])].mhz); late=w[w.session.str[:5].isin(['26-12','18-12'])]; print('stations early',len(early),'late signals',len(late),'on station also early',late.mhz.isin(early).sum(), 'late stations new',len(set(late.mhz)-early))
A=pd.read_csv('data/ml/dataset_design/sources.csv',low_memory=False); C=[c for c in CF if c!='snr_est_db']; R0=A[(A.source=='Real')&(A.label=='WBFM')]; rows=[]
for day in('16-11','26-12'):
    r=R0[R0.session.str.startswith(day)]; iq=(r[CF].quantile(.75)-r[CF].quantile(.25))
    for s in('synthetic_v1','GNU Radio','TorchSig','Prototype'):
        a=A[(A.source==s)&(A.label=='WBFM')]; rows.append(dict(day=day,source=s,gap=((a[C].median()-r[C].median()).abs()/iq[C]).median(),covered=np.mean([r[c].between(*a[c].quantile([.01,.99])).mean() for c in C]),auc=dl.separability(a[C].to_numpy(),r[C].to_numpy(),a.cap.to_numpy(),r.cap.to_numpy())))
r1,r2=[R0[R0.session.str.startswith(d)] for d in('16-11','26-12')]; rows.append(dict(day='-',source='real 16-11 against real 26-12',auc=dl.separability(r1[C].to_numpy(),r2[C].to_numpy(),r1.cap.to_numpy(),r2.cap.to_numpy())))
Q=pd.DataFrame(rows); Q.to_csv('data/ml/dataset_design/realism_days.csv',index=False); print(Q.round(2))
P=A[(A.label=='WBFM')]; print(P[P.source.isin(['Real','Prototype','synthetic_v1'])].groupby('source')[CF].median().T.round(2))
X=np.load('data/ml/dataset_design/rw_frames.npy'); idle=X[:,5]<1e-3; rng=np.random.default_rng(0); out=[]
for nm,q in(('idle',idle),('active',~idle)):
    for cn,c in(('level',[4,5]),('DC',[6,7]),('level + DC',[4,5,6,7])):
        tr=rng.choice(np.flatnonzero(q&(X[:,0]==0)),40000,False); te=rng.choice(np.flatnonzero(q&(X[:,0]==2)),20000,False); h=H(max_iter=150).fit(X[tr][:,c],X[tr,1]); out.append((nm,cn,(h.predict(X[te][:,c])==X[te,1]).mean(),np.bincount(X[te,1].astype(int)).max()/len(te)))
pd.DataFrame(out,columns=['frames','using','accuracy','majority']).to_csv('data/ml/dataset_design/rw_leak.csv',index=False); print(out)
T=pd.read_csv('data/ml/dataset_design/downloaded_features.csv'); print(pd.crosstab(T.label+' '+T.source,T.pred).to_string()); print(T[T.label.isin(['QPSK','BPSK'])].groupby(['label','source'])[['snr_est_db','carrier_frac','env_cv','line2_db','line4_db','env_line_db']].median())
