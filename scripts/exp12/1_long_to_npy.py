"""HDF5 of the research generators -> memory-mapped arrays. Run with the tayf-torchsig environment's Python (it has h5py)."""
import h5py, numpy as np, csv
for g in ('gr', 'ts'):
    h = h5py.File(f'data/ml/exp12/outside/{g}_long.h5', 'r'); iq = [k for k in h if isinstance(h[k], h5py.Dataset) and h[k].ndim == 3][0]; m = h['meta'] if 'meta' in h else h
    x = h[iq][:]; np.save(f'data/ml/exp12/outside/{g}_x.npy', (x[:, 0] + 1j * x[:, 1]).astype(np.complex64)); K = ('label', 'snr_db', 'sample_rate_hz', 'obw99_hz')
    C = [[v.decode() if isinstance(v, bytes) else v for v in m[k][:]] for k in K]
    with open(f'data/ml/exp12/outside/{g}_meta.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(K); w.writerows(zip(*C))
    print(g, x.shape, [k for k in m][:40])
