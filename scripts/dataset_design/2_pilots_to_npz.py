import h5py,numpy as np,sys
for g in('gr','ts'):
    h=h5py.File(f'data/ml/dataset_design/{g}.h5','r'); print(g,{k:(v.shape if hasattr(v,'shape') else list(v.keys())) for k,v in h.items()})
    iq=[k for k in h if h[k].__class__.__name__=='Dataset' and h[k].ndim==3][0]; m=h['meta'] if 'meta' in h else h
    s=lambda k:np.array([v.decode() if isinstance(v,bytes) else v for v in m[k][:]])
    x=h[iq][:]; np.savez(f'data/ml/dataset_design/{g}.npz',x=(x[:,0]+1j*x[:,1]).astype(np.complex64),**{k:s(k) for k in('label','tayf_class','snr_db','sample_rate_hz','obw99_hz')})
