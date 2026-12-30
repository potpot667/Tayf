import numpy as np,pandas as pd,tayf
from scipy import signal as sg
from tayf.ml import feature_eval as fe, dataset_lab as dl, synth
def demod(x,fs):
    X=np.fft.fft(x); X[abs(np.fft.fftfreq(len(x),1/fs))>1e5]=0; x=np.fft.ifft(X); f=np.angle(x[1:]*np.conj(x[:-1]))*fs/2/np.pi; f-=np.median(f)
    return f, sg.fftconvolve(f,sg.firwin(129,15e3,fs=fs),'same')
def swing(m,fs): n=int(.005*fs); k=len(m)//n; return m[:k*n].reshape(k,n).std(1)/1e3
grid=np.arange(100,60e3,100); S,W=[],pd.read_csv('data/ml/feature_eval/real_windows.csv'); snr=W[W.n==4096].groupby('sid').snr_est_db.median(); rows=[]; psd={}
def add(src,i,x,fs):
    f,m=demod(x,fs); rows.extend(dict(source=src,signal=i,swing=v) for v in swing(m,fs)[:40]); a,p=sg.welch(f,fs,nperseg=min(len(f),int(fs/100))); psd.setdefault(src,[]).append(np.interp(grid,a,p/np.trapezoid(p[a<6e4],a[a<6e4])))
R=fe.real_signals()
for s in R[R.label=='WBFM'].itertuples():
    if snr[s.sid]>=24: add('real stations',s.sid,fe.channel(s.sid)[:int(s.fs)],s.fs)
for i in range(30): c=dl.wbfm(np.random.default_rng([3,i])); add('prototype',i,c[0],c[2])
for i in range(60): c=synth.GENERATORS['WBFM'](np.random.default_rng(i)); add('today\'s training data',i,c.x,c.fs)
pd.DataFrame(rows).to_csv('data/ml/dataset_design/fm_swing.csv',index=False); P=pd.DataFrame({k:np.median(v,0) for k,v in psd.items()}); P.insert(0,'hz',grid); P.to_csv('data/ml/dataset_design/fm_spectrum.csv',index=False)
print(pd.DataFrame(rows).groupby('source').swing.describe().round(1))
