import glob,h5py,numpy as np,time,sys
from concurrent.futures import ThreadPoolExecutor
from scipy import signal as sg
R=glob.glob('data/Real-World*/*/dataset')[0]; M=["BPSK","QPSK","QAM","GMSK","OFDM","NBFM","WBFM"]; t0=time.time()
A=[]; keep={}
rng=np.random.default_rng(0)
for s in('train','val','test'):
    f=h5py.File(R+f'/subset_{s}.h5'); L=np.stack([f[k][:].ravel().astype(int) for k in('y_mod','y_chan','y_snr')],1); X=f['X']
    for a in range(0,len(X),4096):
        z=X[a:a+4096].astype(np.float32); x=z[...,0]+1j*z[...,1]; m=x.mean(1); p=np.mean(abs(x)**2,1); ac=p-abs(m)**2
        cl=np.mean((abs(z)>=.985).any(2),1)
        # lag-1 correlation of AC part tells band-limited signal from white noise
        y=x-m[:,None]; r1=abs(np.mean(y[:,1:]*np.conj(y[:,:-1]),1))/(ac+1e-12)
        A.append(np.c_[np.full(len(p),{'train':0,'val':1,'test':2}[s]),L[a:a+4096],p,ac,m.real,m.imag,cl,r1])
        if s=='test':
            for k in range(len(x)): 
                if ac[k]>4e-3 or True: keep.setdefault(tuple(L[a+k]),[]).append(z[k].astype(np.float16)) if rng.random()<.12 else None
A=np.concatenate(A).astype(np.float32); np.save('data/ml/dataset_design/rw_frames.npy',A)
k=list(keep); np.savez('data/ml/dataset_design/rw_sample.npz',keys=np.concatenate([[q]*len(keep[q]) for q in k]),x=np.concatenate([np.stack(keep[q]) for q in k]))
print(time.time()-t0,'s'); ac=10*np.log10(A[:,5]+1e-9)
h,e=np.histogram(ac,60); print('AC power hist dB',[(round(float(a)),int(b)) for a,b in zip(e,h) if b>2000])
for c in range(7):
    q=A[:,1]==c; print(M[c],'AC dB pct',np.percentile(ac[q],[5,25,50,75,95]).round(1),'r1',np.percentile(A[q,9],[5,25,50,75,95]).round(2),'clip>0.1%',(A[q,8]>.001).mean().round(3))
