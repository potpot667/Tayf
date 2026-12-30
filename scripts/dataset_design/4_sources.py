import numpy as np,pandas as pd,tayf
from tayf.ml import dataset_lab as dl
from tayf.ml.features import FEATURE_NAMES,extract_many
from tayf.ml.train import CLASSIFIER_FEATURES as CF
from tayf.ml.classify import load_model
if __name__=='__main__':
    out=[]
    for g in('gr','ts'):
        z=np.load(f'data/ml/dataset_design/{g}.npz'); F=extract_many(z['x'],z['sample_rate_hz'],workers=4)
        out.append(pd.DataFrame(F,columns=FEATURE_NAMES).assign(source={'gr':'GNU Radio','ts':'TorchSig'}[g],native=z['label'],label=z['tayf_class'],snr=z['snr_db'],cap=[f'{g}{i}' for i in range(len(F))]))
    P=pd.concat(out); P.to_csv('data/ml/dataset_design/pilot_features.csv',index=False); print(P.groupby(['source','native','label']).size())
    P['label']=P.native.str.split('@').str[0].replace({'AM-DSB':'AM'}).where(~P.native.str.contains('BLE'),'GFSK'); 
    S=pd.read_csv('data/ml/synthetic_v1/features.csv'); S=S[(S.split=='val')&(S.snr_db>=6)]; S=S.assign(source='synthetic_v1',cap=S.group,snr=S.snr_db)
    L=pd.read_csv('data/ml/dataset_design/lab_windows.csv'); L=L[L.found].assign(source='Prototype')
    R=pd.read_csv('data/ml/feature_eval/real_windows.csv'); R=R[R.n==4096].assign(source='Real',cap=lambda d:d.sid)
    A=pd.concat([P.assign(ble=P.native.str.contains('BLE')),S,L,R]); A=A[(A.snr_est_db>=6)&A.label.isin(['WBFM','OOK','GFSK','NBFM','AM','BPSK','QPSK','16QAM'])]
    m=load_model(); m=m[0] if isinstance(m,tuple) else m
    X=A[CF].to_numpy(np.float32); A['pred']=m.classes_[m.predict_proba(X).argmax(1)]; A['ok']=A.pred==A.label
    A[['source','native','label','cap','snr','pred','ok','session',*CF]].to_csv('data/ml/dataset_design/sources.csv',index=False)
    print(A.pivot_table(index='label',columns='source',values='ok').round(2)); print(A[A.label=='WBFM'].groupby('source').pred.value_counts(normalize=True).round(2))
    rng=np.random.default_rng(0); rows=[]
    for l in('WBFM','OOK','GFSK'):
        r=A[(A.source=='Real')&(A.label==l)]; iq=(r[CF].quantile(.75)-r[CF].quantile(.25)).clip(lower=1e-6)
        for s in('synthetic_v1','GNU Radio','TorchSig','Prototype'):
            a=A[(A.source==s)&(A.label==l)]
            if s=='TorchSig' and l=='GFSK': a=a[a.native.str.contains('BLE')]
            # same strength range as the real windows, so level alone does not decide
            lo,hi=r.snr_est_db.quantile([.02,.98]); a2=a[a.snr_est_db.between(lo-3,hi+3)]
            gap=((a2[CF].median()-r[CF].median()).abs()/iq); C=[c for c in CF if c!='snr_est_db']
            u=np.nan if len(a2)<25 else dl.separability(a2[C].to_numpy(),r[C].to_numpy(),a2.cap.to_numpy(),r.cap.to_numpy())
            cover=np.mean([((r[c]>=a[c].quantile(.01))&(r[c]<=a[c].quantile(.99))).mean() for c in CF]) if len(a) else np.nan
            rows.append(dict(label=l,source=s,n=len(a),n_matched=len(a2),auc=u,median_gap=gap.median(),covered=cover))
    Q=pd.DataFrame(rows); Q.to_csv('data/ml/dataset_design/realism.csv',index=False); print(Q.round(2).to_string())
