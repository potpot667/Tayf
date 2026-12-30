import numpy as np,pandas as pd,tayf
from tayf.ml import dataset_lab as dl
from tayf.ml.features import FEATURE_NAMES,extract
from tayf.ml.train import CLASSIFIER_FEATURES as CF
from tayf.ml.classify import load_model
from sklearn.ensemble import HistGradientBoostingClassifier as H
M=["BPSK","QPSK","QAM","GMSK","OFDM","NBFM","WBFM"]; A=np.load('data/ml/dataset_design/rw_frames.npy'); rng=np.random.default_rng(0)
idle=A[:,5]<1e-3; X=A[:,4:]; r=[]
for nm,q in(('idle',idle),('active',~idle)):
    tr=rng.choice(np.flatnonzero(q&(A[:,0]==0)),40000,False); te=np.flatnonzero(q&(A[:,0]==2)); te=rng.choice(te,min(20000,len(te)),False)
    h=H(max_iter=120).fit(X[tr],A[tr,1]); p=h.predict(X[te]); maj=np.bincount(A[te,1].astype(int)).max()/len(te); r.append((nm,(p==A[te,1]).mean(),maj)); print(r[-1])
te=A[:,0]==2; print('ceiling if idle guessed at majority', (~idle[te]).mean()+idle[te].mean()*r[0][2],'and with the idle score above',(~idle[te]).mean()+idle[te].mean()*r[0][1])
D=np.load('data/ml/dataset_design/rw_sample.npz'); k=D['keys']; z=D['x'].astype(np.float32); x=z[...,0]+1j*z[...,1]; x=x-x.mean(1,keepdims=True); a=np.mean(abs(x)**2,1)>1e-3
m=load_model(); m=m[0] if isinstance(m,tuple) else m; cl=m.classes_; rows=[]
def run(y,fs,lab,src): F=extract(y,fs); rows.append(dict(source=src,label=lab,**F))
for c,l in enumerate(["BPSK","QPSK","16QAM","GMSK","OFDM","NBFM","WBFM"]):
    for h in(0,1):
        i=np.flatnonzero((k[:,0]==c)&(k[:,1]==h)&a); i=rng.choice(i,min(120,len(i)),False)
        for j in i: run(x[j],2e6,l,'downloaded, clean' if h==0 else 'downloaded, multipath')
for l in("BPSK","QPSK","16QAM"):
    for i in range(60):
        g=np.random.default_rng(i); w,on,fs,_,p=dl.MAKERS[l](g); w=w[5000:5000+4096]; s=1/np.sqrt(np.mean(abs(w)**2)); n=(g.standard_normal(4096)+1j*g.standard_normal(4096))*np.sqrt(10**-2.7*8/2)
        w=w*s+n; run(w,fs,l,'ours, 4096 samples'); run(w[:1024],fs,l,'ours, 1024 samples')
T=pd.DataFrame(rows); T['pred']=cl[m.predict_proba(T[CF].to_numpy(np.float32)).argmax(1)]; T['ok']=T.pred==T.label; T.to_csv('data/ml/dataset_design/downloaded_features.csv',index=False)
print(T.pivot_table(index='label',columns='source',values='ok').round(2)); print(pd.crosstab(T.label+' '+T.source,T.pred))
