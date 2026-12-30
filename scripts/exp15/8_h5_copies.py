"""Do the .npy copies hold everything that is in the two generator files? (torchsig environment, it has h5py)"""
import sys, h5py, numpy as np
g = sys.argv[1]; h = h5py.File(f"data/ml/exp12/outside/{g}_long.h5", "r"); x = np.load(f"data/ml/exp12/outside/{g}_x.npy", mmap_mode="r"); d = h[[k for k in h if isinstance(h[k], h5py.Dataset) and h[k].ndim == 3][0]]
bad = sum(not np.array_equal((a := d[i:i + 32])[:, 0] + 1j * a[:, 1], x[i:i + 32]) for i in range(0, len(d), 32)); m = h["meta"] if "meta" in h else h
print(g, d.shape, d.dtype, x.shape, "blocks that differ:", bad, "| other fields:", [k for k in m])
